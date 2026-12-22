"""HR ``planning_rollout_runner`` BasePlannerSUT decorator for OT-MPC post-processing.

Wraps any upstream tractor-only two-stage truck planner SUT (e.g., FlowDrive
Guard ``8 x 0.5 s`` or PlanTF-Truck ``50 x 0.1 s`` with
``includes_trailer_path_optimizer=false``), transforms the ``ObservationFrame``
and upstream ``PlannedTrajectory`` into Ego-Local coordinates, runs 49t
articulated tractor-trailer SCD OT-MPC refinement, and returns a refined ENU
``PlannedTrajectory`` with ``includes_trailer_path_optimizer=True``.

Duck-typed against ``planning_rollout_runner.sut.base`` so ``etd`` carries no
hard import dependency on ``planning_rollout_runner``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from etd.planning.adapters.frame import (
    points_world_to_ego,
    trajectory_ego_to_world,
    trajectory_world_to_ego,
    vec_world_to_ego,
    wrap_angle_np,
)
from etd.planning.scd import decode_knots
from etd.planning.truck import (
    OTMPCTruckPostProcessor,
    TruckModel,
    TruckPlannerConfig,
    TruckScenario,
    generate_e2e_truck_priors,
    mrm_brake_knots,
    waypoints_to_knots,
)


@dataclass(frozen=True)
class RefinedPlannedTrajectory:
    """Fallback container matching ``planning_rollout_runner.sut.base.PlannedTrajectory``."""

    points_enu: np.ndarray
    rel_times_s: np.ndarray
    valid_mask: np.ndarray
    infer_ms: float = 0.0
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


class OTMPCTrailerPostProcessSUT:
    """``BasePlannerSUT``-compatible decorator adding 49t trailer-aware OT-MPC.

    Args:
        upstream_sut: Any planner SUT exposing ``reset(metadata)`` and
            ``step(obs) -> PlannedTrajectory``.
        config: :class:`TruckPlannerConfig` for the SCD OT-MPC post-processor.
        model: 49t articulated truck parameters (defaults to ``articulated_truck_49t_v1``).
        lane_half_width: Half-width of drivable corridor in Ego-Local y (meters).
        max_agents: Fixed padded obstacle count to prevent JAX JIT retracing.
        seed: Base PRNG seed for SCD sampling.
    """

    includes_trailer_path_optimizer: bool = True

    def __init__(
        self,
        upstream_sut: Any,
        config: TruckPlannerConfig | None = None,
        model: TruckModel | None = None,
        lane_half_width: float = 5.75,
        max_agents: int = 16,
        seed: int = 0,
    ) -> None:
        self.upstream_sut = upstream_sut
        self.config = config or TruckPlannerConfig()
        self.model = model or TruckModel()
        self.lane_half_width = float(lane_half_width)
        self.max_agents = int(max_agents)
        self.seed = int(seed)

        base_tag = getattr(upstream_sut, "model_tag", "upstream")
        self.model_tag = f"{base_tag}_otmpc_trailer"
        self.model_sha256 = getattr(upstream_sut, "model_sha256", "")

        self.post_processor = OTMPCTruckPostProcessor(self.config)
        self._key = jax.random.key(self.seed)
        self._planner_state = None

    def reset(self, scenario_metadata: Mapping[str, Any] | None = None) -> None:
        if hasattr(self.upstream_sut, "reset"):
            self.upstream_sut.reset(scenario_metadata)
        self._key = jax.random.key(self.seed)
        self._planner_state = None

    def reset_batch(self, metadata_list: Sequence[Mapping[str, Any] | None]) -> None:
        if metadata_list:
            self.reset(metadata_list[0])

    def _build_local_obstacles(
        self,
        obs: Any,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Extract valid agents into fixed-shape ``(max_agents, ...)`` Ego-Local OBB arrays."""
        poses = np.asarray(obs.agents_pose, dtype=np.float32)
        vels = np.asarray(obs.agents_vel, dtype=np.float32)
        sizes = np.asarray(obs.agents_size, dtype=np.float32)
        valid = np.asarray(obs.agents_valid_mask, dtype=bool)

        k_cap = self.max_agents
        obs_xy = np.full((k_cap, 2), 1e4, dtype=np.float32)
        obs_r = np.zeros((k_cap,), dtype=np.float32)
        obs_v = np.zeros((k_cap, 2), dtype=np.float32)
        obs_yaw = np.zeros((k_cap,), dtype=np.float32)
        obs_size = np.zeros((k_cap, 2), dtype=np.float32)

        if poses.shape[0] > 0 and np.any(valid):
            idx = np.flatnonzero(valid)
            local_xy = points_world_to_ego(poses[idx, :2], ego_x, ego_y, ego_yaw)
            dists = np.linalg.norm(local_xy, axis=-1)
            order = np.argsort(dists)[:k_cap]
            sel = idx[order]
            n_sel = len(sel)

            obs_xy[:n_sel] = local_xy[order]
            obs_v[:n_sel] = vec_world_to_ego(vels[sel, :2], ego_yaw)
            obs_yaw[:n_sel] = wrap_angle_np(poses[sel, 2] - ego_yaw).astype(np.float32)
            obs_size[:n_sel] = np.maximum(sizes[sel, :2], 0.3)

        return (
            jnp.asarray(obs_xy),
            jnp.asarray(obs_r),
            jnp.asarray(obs_v),
            jnp.asarray(obs_yaw),
            jnp.asarray(obs_size),
        )

    def step(self, obs: Any) -> Any:
        """Run upstream SUT then refine its ENU trajectory with 49t trailer OT-MPC."""
        t0 = time.perf_counter()
        upstream_traj = self.upstream_sut.step(obs)

        es = obs.ego_state
        ego_x = float(es.x)
        ego_y = float(es.y)
        ego_yaw = float(es.yaw_rad)
        ego_v = float(es.speed_mps)
        ego_a = float(getattr(es, "accel_mps2", 0.0))
        ego_steer = float(getattr(es, "steer_rad", 0.0))
        tr_yaw_world = getattr(es, "trailer_yaw_rad", None)
        tr_yaw_local = (
            float(wrap_angle_np(float(tr_yaw_world) - ego_yaw))
            if tr_yaw_world is not None
            else 0.0
        )

        ego_local = jnp.array(
            [0.0, 0.0, 0.0, ego_v, ego_a, ego_steer, tr_yaw_local],
            dtype=jnp.float32,
        )
        obs_xy, obs_r, obs_v, obs_yaw, obs_size = self._build_local_obstacles(
            obs, ego_x, ego_y, ego_yaw,
        )

        cruise_v = max(ego_v, 0.0)
        up_pts = np.asarray(upstream_traj.points_enu, dtype=np.float32)
        up_times = np.asarray(upstream_traj.rel_times_s, dtype=np.float32)
        if up_pts.shape[0] > 0:
            cruise_v = max(float(np.nanmedian(up_pts[:, 3])), 0.0)

        scenario = TruckScenario(
            initial_state=ego_local,
            cruise_speed=cruise_v,
            lane_y_min=-self.lane_half_width,
            lane_y_max=self.lane_half_width,
            obstacles=obs_xy,
            obstacle_radii=obs_r,
            obstacle_velocities=obs_v,
            obstacle_yaws=obs_yaw,
            obstacle_sizes=obs_size,
            model=self.model,
            safe_margin=0.5,
            prior_weight=1.0,
        )

        if self._planner_state is None:
            self._planner_state = self.post_processor.reset(self._key, scenario)

        # Convert upstream ENU trajectory into Ego-Local spline knots and augment
        # with local maneuver seeds so SCD always has multi-modal coverage.
        basis = self.post_processor.basis
        rule_priors = generate_e2e_truck_priors(ego_local, scenario, basis)
        if up_pts.shape[0] > 0:
            up_local = trajectory_world_to_ego(up_pts, ego_x, ego_y, ego_yaw)
            up_knots = waypoints_to_knots(
                ego_local,
                jnp.asarray(up_local[None, :, :]),
                jnp.asarray(up_times),
                self.model,
                basis,
            )  # (1, 2*n_knots)
            priors = jnp.concatenate([up_knots, rule_priors], axis=0)
        else:
            priors = rule_priors

        self._key, sub = jax.random.split(self._key)
        _, self._planner_state, info = self.post_processor.plan(
            sub, self._planner_state, scenario, ego_local, priors,
        )

        # Decode best safe refined particle (or MRM) into full ENU rollout trajectory.
        particles = self._planner_state.knots
        costs, is_safe = scenario.evaluate_knots(ego_local, particles, basis, priors)
        any_safe = bool(jnp.any(is_safe))
        if any_safe:
            best_idx = int(jnp.argmin(jnp.where(is_safe, costs, jnp.inf)))
            chosen_knots = particles[best_idx]
        elif self.config.enable_mrm_gate:
            chosen_knots = mrm_brake_knots(ego_local, scenario, basis)
        else:
            chosen_knots = particles[int(jnp.argmin(costs))]

        u_seq = jnp.clip(decode_knots(chosen_knots, basis, control_dim=2), -1.0, 1.0)
        rollout_local = np.asarray(self.model.rollout(ego_local, u_seq), dtype=np.float32)
        traj_local = np.stack(
            [
                rollout_local[:, 0],
                rollout_local[:, 1],
                rollout_local[:, 2],
                rollout_local[:, 3],
            ],
            axis=-1,
        )
        points_enu = trajectory_ego_to_world(traj_local, ego_x, ego_y, ego_yaw)
        rel_times = (
            np.arange(1, self.config.horizon + 1, dtype=np.float32) * self.model.dt
        )
        valid_mask = np.all(np.isfinite(points_enu), axis=1)
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        diag = dict(getattr(upstream_traj, "diagnostics", {}) or {})
        diag.update({
            "otmpc_is_safe": bool(info["is_safe"]),
            "otmpc_mrm_triggered": bool(info["mrm_triggered"]),
            "otmpc_best_cost": float(info["best_cost"]),
            "otmpc_coupling_ess": float(info["coupling_ess"]),
            "otmpc_total_ms": elapsed_ms,
        })

        # Return the same PlannedTrajectory class as upstream when compatible.
        traj_cls = type(upstream_traj)
        try:
            return traj_cls(
                points_enu=points_enu,
                rel_times_s=rel_times,
                valid_mask=valid_mask,
                infer_ms=elapsed_ms,
                diagnostics=diag,
            )
        except TypeError:
            return RefinedPlannedTrajectory(
                points_enu=points_enu,
                rel_times_s=rel_times,
                valid_mask=valid_mask,
                infer_ms=elapsed_ms,
                diagnostics=diag,
            )


__all__ = ["OTMPCTrailerPostProcessSUT", "RefinedPlannedTrajectory"]

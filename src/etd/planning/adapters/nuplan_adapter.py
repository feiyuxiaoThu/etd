"""nuPlan + PlanTF world-frame adapter for OT-MPC (SCD) post-processing.

Translates nuPlan world-frame ego states, tracked obstacles, and multimodal
upstream trajectories (e.g., PlanTF ``(K, T, 4)``) into Ego-Local coordinates,
runs SCD OT-MPC refinement, and maps the refined trajectory back to nuPlan
world coordinates.

Supports both nuPlan's default Pacifica passenger vehicle profile and the
``articulated_truck_49t_v1`` heavy-truck profile for heterogeneous cross-domain
evaluation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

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

# nuPlan Pacifica vehicle profile (matches contingency_planner/python/nuplan_adapter.py)
NUPLAN_PASSENGER_MODEL = TruckModel(
    tractor_length=5.176,
    tractor_width=2.297,
    tractor_wheelbase=3.089,
    tractor_rear_overhang=1.1,
    hitch_offset=0.0,
    trailer_length=0.0,
    trailer_width=0.0,
    trailer_wheelbase=3.089,
    trailer_rear_overhang=0.0,
    v_max=20.0,
    a_min=-4.5,
    a_max=2.5,
    steer_max=0.60,
    steer_rate_max=0.65,
    jerk_max=3.5,
    brake_lag_tau=0.15,
    a_lat_max=3.5,
)

VEHICLE_PROFILES: dict[str, TruckModel] = {
    "passenger": NUPLAN_PASSENGER_MODEL,
    "articulated_truck_49t": TruckModel(),
}


@dataclass(frozen=True)
class NuPlanPostProcessResult:
    """World-frame refined trajectory and diagnostics returned to nuPlan."""

    trajectory_world: np.ndarray   # (H, 4) float32 [x, y, yaw_rad, speed_mps]
    rel_times_s: np.ndarray        # (H,) float32
    is_safe: bool
    mrm_triggered: bool
    best_cost: float
    coupling_ess: float
    infer_ms: float
    overrode_incumbent: bool = True


class NuPlanOTMPCAdapter:
    """Thin nuPlan adapter for refining PlanTF / multimodal E2E trajectories.

    Args:
        vehicle_profile: ``"passenger"`` (nuPlan Pacifica) or
            ``"articulated_truck_49t"`` (49t semi-trailer stress test).
        config: :class:`TruckPlannerConfig` for SCD OT-MPC.
        max_obstacles: Fixed padded obstacle count for zero-retrace JAX JIT.
        seed: PRNG seed.
    """

    def __init__(
        self,
        vehicle_profile: str = "passenger",
        config: TruckPlannerConfig | None = None,
        max_obstacles: int = 16,
        seed: int = 0,
    ) -> None:
        if vehicle_profile not in VEHICLE_PROFILES:
            raise ValueError(
                f"Unknown vehicle_profile {vehicle_profile!r}; "
                f"expected one of {sorted(VEHICLE_PROFILES)}"
            )
        self.vehicle_profile = vehicle_profile
        self.model = VEHICLE_PROFILES[vehicle_profile]
        self.config = config or TruckPlannerConfig()
        self.max_obstacles = int(max_obstacles)
        self.seed = int(seed)

        self.post_processor = OTMPCTruckPostProcessor(self.config)
        self._key = jax.random.key(self.seed)
        self._planner_state = None

    def reset(self) -> None:
        self._key = jax.random.key(self.seed)
        self._planner_state = None

    def plan_world_frame(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ego_speed: float,
        upstream_trajs_world: np.ndarray,
        rel_times_s: np.ndarray,
        obstacles_world: np.ndarray | None = None,
        ego_accel: float = 0.0,
        ego_steer: float = 0.0,
        trailer_yaw_world: float | None = None,
        lane_y_bounds_local: tuple[float, float] = (-5.75, 5.75),
        safe_margin: float = 0.35,
        prior_weight: float = 1.5,
        map_sdf_grid: np.ndarray | None = None,
        map_sdf_origin: np.ndarray | None = None,
        map_sdf_res: float = 0.5,
        incumbent_arbitration: bool = False,
        arbitration_margin: float = 5.0,
    ) -> NuPlanPostProcessResult:
        """Refine world-frame PlanTF / E2E trajectories via Ego-Local OT-MPC.

        Args:
            ego_x, ego_y, ego_yaw, ego_speed: Current ego pose & speed in world frame.
            upstream_trajs_world: Upstream trajectory(ies), shape ``(T, 4)`` or
                ``(K, T, 4)`` with columns ``[x, y, yaw_rad, speed_mps]``.
            rel_times_s: Relative timestamps ``(T,)`` of the upstream waypoints.
            obstacles_world: Optional dynamic obstacles, either ``(M, 5)``
                ``[x, y, vx, vy, radius]`` or ``(M, 7)`` exact OBB
                ``[x, y, vx, vy, yaw, length, width]`` in world frame.
            ego_accel, ego_steer: Current longitudinal accel and steering angle.
            trailer_yaw_world: Optional trailer yaw (used for ``articulated_truck_49t``).
            lane_y_bounds_local: ``(y_min, y_max)`` drivable corridor in Ego-Local frame.
            safe_margin: Soft obstacle clearance buffer in meters.
            prior_weight: E2E prior anchor weight.
        """
        t0 = time.perf_counter()

        tr_yaw_local = (
            float(wrap_angle_np(trailer_yaw_world - ego_yaw))
            if trailer_yaw_world is not None
            else 0.0
        )
        ego_local = jnp.array(
            [0.0, 0.0, 0.0, ego_speed, ego_accel, ego_steer, tr_yaw_local],
            dtype=jnp.float32,
        )

        # Pad obstacles to fixed max_obstacles in Ego-Local frame.
        k_cap = self.max_obstacles
        obs_xy = np.full((k_cap, 2), 1e4, dtype=np.float32)
        obs_v = np.zeros((k_cap, 2), dtype=np.float32)
        obs_r = np.zeros((k_cap,), dtype=np.float32)
        use_obb = (
            obstacles_world is not None
            and len(obstacles_world) > 0
            and np.asarray(obstacles_world).shape[1] >= 7
        )
        obs_yaw = np.zeros((k_cap,), dtype=np.float32) if use_obb else None
        obs_size = np.zeros((k_cap, 2), dtype=np.float32) if use_obb else None

        if obstacles_world is not None and len(obstacles_world) > 0:
            arr = np.asarray(obstacles_world, dtype=np.float32)
            local_xy = points_world_to_ego(arr[:, :2], ego_x, ego_y, ego_yaw)
            dists = np.linalg.norm(local_xy, axis=-1)
            order = np.argsort(dists)[:k_cap]
            n_sel = len(order)
            obs_xy[:n_sel] = local_xy[order]
            obs_v[:n_sel] = vec_world_to_ego(arr[order, 2:4], ego_yaw)
            if use_obb:
                obs_yaw[:n_sel] = wrap_angle_np(arr[order, 4] - ego_yaw).astype(np.float32)
                obs_size[:n_sel] = arr[order, 5:7]
            else:
                obs_r[:n_sel] = arr[order, 4]

        up_arr = np.asarray(upstream_trajs_world, dtype=np.float32)
        if up_arr.ndim == 2:
            up_arr = up_arr[None, :, :]
        # Preserve stopped / low-speed ego intent (never force a stopped car to accelerate).
        cruise_v = (
            max(float(np.nanmedian(up_arr[0, :, 3])), 0.0)
            if up_arr.size > 0
            else max(ego_speed, 0.0)
        )

        has_map_sdf = map_sdf_grid is not None and map_sdf_origin is not None
        scenario = TruckScenario(
            initial_state=ego_local,
            cruise_speed=cruise_v,
            lane_y_min=float(lane_y_bounds_local[0]),
            lane_y_max=float(lane_y_bounds_local[1]),
            obstacles=jnp.asarray(obs_xy),
            obstacle_radii=jnp.asarray(obs_r),
            obstacle_velocities=jnp.asarray(obs_v),
            obstacle_yaws=jnp.asarray(obs_yaw) if obs_yaw is not None else None,
            obstacle_sizes=jnp.asarray(obs_size) if obs_size is not None else None,
            map_sdf_grid=jnp.asarray(map_sdf_grid, dtype=jnp.float32) if has_map_sdf else None,
            map_sdf_origin=(
                jnp.asarray(map_sdf_origin, dtype=jnp.float32) if has_map_sdf else None
            ),
            map_sdf_res=float(map_sdf_res),
            model=self.model,
            safe_margin=safe_margin,
            prior_weight=prior_weight,
            # On real curved HD maps, do not pull turning trajectories toward y=0 / yaw=0.
            lane_weight=0.0 if has_map_sdf else 0.6,
            yaw_weight=0.0 if has_map_sdf else 15.0,
        )

        if self._planner_state is None:
            self._planner_state = self.post_processor.reset(self._key, scenario)

        basis = self.post_processor.basis
        up_local = trajectory_world_to_ego(up_arr, ego_x, ego_y, ego_yaw)
        up_knots = waypoints_to_knots(
            ego_local,
            jnp.asarray(up_local),
            jnp.asarray(rel_times_s, dtype=jnp.float32),
            self.model,
            basis,
        )
        rule_priors = generate_e2e_truck_priors(ego_local, scenario, basis)
        priors = jnp.concatenate([up_knots, rule_priors], axis=0)

        self._key, sub = jax.random.split(self._key)
        _, self._planner_state, info = self.post_processor.plan(
            sub, self._planner_state, scenario, ego_local, priors,
        )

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
        traj_world = trajectory_ego_to_world(traj_local, ego_x, ego_y, ego_yaw)
        rel_times_out = (
            np.arange(1, self.config.horizon + 1, dtype=np.float32) * self.model.dt
        )

        # Optional safety-first incumbent arbitration: preserve upstream top-1
        # when it is already causally safe and not meaningfully worse than OT-MPC.
        overrode = True
        if incumbent_arbitration and up_knots.shape[0] > 0:
            raw_c, raw_s = scenario.evaluate_knots(ego_local, up_knots[:1], basis, priors)
            ot_c, ot_s = scenario.evaluate_knots(
                ego_local, chosen_knots[None, :], basis, priors,
            )
            raw_is_safe = bool(raw_s[0])
            ot_is_safe = bool(ot_s[0])
            if raw_is_safe and (
                (not ot_is_safe)
                or float(ot_c[0]) >= float(raw_c[0]) - arbitration_margin
            ):
                # Resample exact upstream top-1 world trajectory onto rel_times_out.
                t_src = np.concatenate([[0.0], np.asarray(rel_times_s, dtype=np.float64)])
                x_src = np.concatenate([[ego_x], up_arr[0, :, 0]])
                y_src = np.concatenate([[ego_y], up_arr[0, :, 1]])
                th_src = np.unwrap(np.concatenate([[ego_yaw], up_arr[0, :, 2]]))
                v_src = np.concatenate([[ego_speed], up_arr[0, :, 3]])
                traj_world = np.stack(
                    [
                        np.interp(rel_times_out, t_src, x_src),
                        np.interp(rel_times_out, t_src, y_src),
                        wrap_angle_np(np.interp(rel_times_out, t_src, th_src)),
                        np.interp(rel_times_out, t_src, v_src),
                    ],
                    axis=-1,
                ).astype(np.float32)
                overrode = False

        return NuPlanPostProcessResult(
            trajectory_world=traj_world,
            rel_times_s=rel_times_out,
            is_safe=bool(info["is_safe"]),
            mrm_triggered=bool(info["mrm_triggered"]),
            best_cost=float(info["best_cost"]),
            coupling_ess=float(info["coupling_ess"]),
            infer_ms=(time.perf_counter() - t0) * 1e3,
            overrode_incumbent=overrode,
        )


__all__ = [
    "NUPLAN_PASSENGER_MODEL",
    "NuPlanOTMPCAdapter",
    "NuPlanPostProcessResult",
    "VEHICLE_PROFILES",
]

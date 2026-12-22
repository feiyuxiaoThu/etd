"""L4 Autonomous Truck kinematics, road corridor, and E2E post-processing.

Models an 8.0 m x 2.55 m L4 heavy truck with strict actuator rate limits
(jerk, steering rate), a 3-disc vehicle body footprint, road boundary
compliance (DAC), and moving traffic obstacles.

Provides three post-processors that consume multimodal E2E prior knot
sequences and refine them into safe, dynamically feasible controls:

* :class:`RawE2EPriorPlanner` — selects the best unrefined E2E prior.
* :class:`MPPITruckPostProcessor` — standard single-mean MPPI (``N=1``)
  refinement around the best prior / warm-start.
* :class:`OTMPCTruckPostProcessor` — Sinkhorn Coordinate Descent (SCD,
  arXiv:2605.02147 Alg. 2) in cubic B-spline knot space with E2E priors
  as Eq. (18) global anchors and a fail-closed MRM safety gate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from etd.planning.scd import (
    SCDConfig,
    decode_knots,
    fit_knots,
    make_bspline_basis,
    scd_step,
)

# ---------------------------------------------------------------------------
# L4 Truck model (6D state with actuator states a, steer)
# ---------------------------------------------------------------------------


class TruckModel(NamedTuple):
    """L4 heavy-truck kinematic bicycle with jerk and steer-rate limits.

    State is ``(px, py, yaw, v, a, steer)``, shape ``(6,)``.
    Control is normalized ``(a_cmd, steer_cmd) in [-1, 1]^2``.
    """

    wheelbase: float = 4.5
    length: float = 8.0
    width: float = 2.55
    dt: float = 0.1
    v_min: float = 0.0
    v_max: float = 15.0
    a_min: float = -4.0
    a_max: float = 2.0
    steer_max: float = 0.45
    jerk_max: float = 2.5
    steer_rate_max: float = 0.35
    a_lat_max: float = 2.5

    @property
    def disc_radius(self) -> float:
        """Radius of each body-envelope disc (half truck width)."""
        return 0.5 * self.width

    @property
    def disc_offsets(self) -> jnp.ndarray:
        """Longitudinal offsets of the 3 body discs from rear axle, shape ``(3,)``."""
        return jnp.array(
            [-0.15 * self.length, 0.25 * self.length, 0.65 * self.length],
            dtype=jnp.float32,
        )

    def footprint_centers(
        self,
        pos: jnp.ndarray,   # (..., 2)
        yaw: jnp.ndarray,   # (...,)
    ) -> jnp.ndarray:       # (..., 3, 2)
        """Compute the 3 disc centers covering the 8.0 m truck body."""
        offsets = self.disc_offsets  # (3,)
        cos_y = jnp.cos(yaw)[..., None]  # (..., 1)
        sin_y = jnp.sin(yaw)[..., None]  # (..., 1)
        dx = cos_y * offsets
        dy = sin_y * offsets
        return jnp.stack([pos[..., 0:1] + dx, pos[..., 1:2] + dy], axis=-1)

    def lateral_accel(
        self,
        v: jnp.ndarray,
        steer: jnp.ndarray,
    ) -> jnp.ndarray:
        """Instantaneous lateral acceleration ``v^2 * tan(steer) / L``."""
        return (v * v) * jnp.tan(steer) / self.wheelbase

    def step_state(
        self,
        state: jnp.ndarray,     # (6,)
        u_norm: jnp.ndarray,    # (2,)
    ) -> jnp.ndarray:           # (6,)
        """Advance truck state by one dt with jerk & steer-rate clamping."""
        u = jnp.clip(u_norm, -1.0, 1.0)
        px, py, yaw, v, a, steer = (
            state[0], state[1], state[2], state[3], state[4], state[5],
        )

        a_cmd = jnp.where(u[0] >= 0.0, u[0] * self.a_max, u[0] * (-self.a_min))
        steer_cmd = u[1] * self.steer_max

        da = jnp.clip(
            a_cmd - a, -self.jerk_max * self.dt, self.jerk_max * self.dt,
        )
        dsteer = jnp.clip(
            steer_cmd - steer,
            -self.steer_rate_max * self.dt,
            self.steer_rate_max * self.dt,
        )

        a_next = jnp.clip(a + da, self.a_min, self.a_max)
        steer_next = jnp.clip(steer + dsteer, -self.steer_max, self.steer_max)

        v_next = jnp.clip(v + self.dt * a_next, self.v_min, self.v_max)
        px_next = px + self.dt * v_next * jnp.cos(yaw)
        py_next = py + self.dt * v_next * jnp.sin(yaw)
        yaw_next = yaw + self.dt * v_next / self.wheelbase * jnp.tan(steer_next)

        return jnp.stack([px_next, py_next, yaw_next, v_next, a_next, steer_next])

    def rollout(
        self,
        state: jnp.ndarray,     # (6,)
        u_norm: jnp.ndarray,    # (H, 2)
    ) -> jnp.ndarray:           # (H, 6)
        """Roll out a control sequence via ``jax.lax.scan``."""

        def body(s: jnp.ndarray, u: jnp.ndarray):
            s = self.step_state(s, u)
            return s, s

        _, traj = jax.lax.scan(body, state, u_norm)
        return traj


# ---------------------------------------------------------------------------
# Road & obstacle scenario
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TruckScenario:
    """Highway / arterial L4 truck scenario with corridor and moving traffic.

    Attributes:
        initial_state: ``(px, py, yaw, v, a, steer)``, shape ``(6,)``.
        goal_x: Target longitudinal progress distance in meters.
        target_lane_y: Preferred lane centerline y-coordinate.
        cruise_speed: Desired longitudinal cruise speed in m/s.
        lane_y_min: Right drivable road boundary (hard DAC limit).
        lane_y_max: Left drivable road boundary (hard DAC limit).
        obstacles: Dynamic obstacle centers, shape ``(K, 2)``.
        obstacle_radii: Obstacle disc radii, shape ``(K,)``.
        obstacle_velocities: Obstacle velocities, shape ``(K, 2)``.
        model: L4 truck dynamics.
        safe_margin: Soft clearance buffer beyond contact distance (m).
        collision_weight: Hard-ish collision penalty weight.
        margin_weight: Soft obstacle intrusion penalty weight.
        road_weight: Drivable-area (DAC) violation penalty weight.
        lat_accel_weight: Lateral acceleration excess penalty weight.
        lane_weight: Target lane deviation penalty weight.
        speed_weight: Cruise speed tracking penalty weight.
        yaw_weight: Heading alignment penalty weight.
        comfort_weight: Control effort / smoothness penalty weight.
        prior_weight: Lightweight E2E prior anchor penalty weight.
        box_weight: Knot box ``[-1, 1]`` violation penalty weight.
    """

    initial_state: jnp.ndarray
    goal_x: float = 95.0
    target_lane_y: float = 0.0
    cruise_speed: float = 12.0
    lane_y_min: float = -5.5
    lane_y_max: float = 5.5
    obstacles: jnp.ndarray = field(
        default_factory=lambda: jnp.zeros((0, 2), dtype=jnp.float32),
    )
    obstacle_radii: jnp.ndarray = field(
        default_factory=lambda: jnp.zeros((0,), dtype=jnp.float32),
    )
    obstacle_velocities: jnp.ndarray | None = None
    model: TruckModel = TruckModel()
    safe_margin: float = 0.8
    collision_weight: float = 8000.0
    margin_weight: float = 250.0
    road_weight: float = 4000.0
    lat_accel_weight: float = 120.0
    lane_weight: float = 0.6
    speed_weight: float = 0.8
    yaw_weight: float = 15.0
    comfort_weight: float = 2.0
    prior_weight: float = 0.25
    box_weight: float = 200.0

    @property
    def resolved_velocities(self) -> jnp.ndarray:
        if self.obstacle_velocities is None:
            return jnp.zeros_like(self.obstacles)
        return self.obstacle_velocities

    def advance_obstacles(self, dt: float | None = None) -> TruckScenario:
        if self.obstacle_velocities is None or self.obstacles.shape[0] == 0:
            return self
        step_dt = self.model.dt if dt is None else dt
        return replace(
            self,
            obstacles=self.obstacles + step_dt * self.obstacle_velocities,
        )

    def obstacle_positions_over_horizon(self, horizon: int) -> jnp.ndarray:
        """Predicted obstacle centers over rollout steps, shape ``(H, K, 2)``."""
        t = (
            jnp.arange(1, horizon + 1, dtype=self.obstacles.dtype)
            * self.model.dt
        )[:, None, None]
        return self.obstacles[None, :, :] + t * self.resolved_velocities[None, :, :]

    def road_margin(self, state: jnp.ndarray) -> jnp.ndarray:
        """Minimum signed margin from the 3 truck discs to road edges (scalar)."""
        discs = self.model.footprint_centers(state[:2], state[2])  # (3, 2)
        y_discs = discs[:, 1]
        r = self.model.disc_radius
        margin_lo = y_discs - r - self.lane_y_min
        margin_hi = self.lane_y_max - (y_discs + r)
        return jnp.min(jnp.minimum(margin_lo, margin_hi))

    def swept_min_gap(
        self,
        state: jnp.ndarray,
        u_norm: jnp.ndarray,
        n_substeps: int = 5,
    ) -> jnp.ndarray:
        """Minimum swept 3-disc clearance against moving obstacles over one dt."""
        if self.obstacles.shape[0] == 0:
            return jnp.asarray(jnp.inf)
        nxt = self.model.step_state(state, u_norm)
        s = jnp.linspace(0.0, 1.0, n_substeps + 2)  # (S,)
        pos = state[:2] + s[:, None] * (nxt[:2] - state[:2])  # (S, 2)
        yaw = state[2] + s * (nxt[2] - state[2])              # (S,)
        discs = self.model.footprint_centers(pos, yaw)        # (S, 3, 2)
        obs = (
            self.obstacles[None, :, :]
            + (s * self.model.dt)[:, None, None]
            * self.resolved_velocities[None, :, :]
        )                                                     # (S, K, 2)
        # (S, 3, K)
        dist = jnp.linalg.norm(discs[:, :, None, :] - obs[:, None, :, :], axis=-1)
        gaps = dist - (self.obstacle_radii[None, None, :] + self.model.disc_radius)
        return jnp.min(gaps)

    def evaluate_knots(
        self,
        start: jnp.ndarray,             # (6,)
        knots_flat: jnp.ndarray,        # (M, 2 * n_knots)
        basis: jnp.ndarray,             # (H, n_knots)
        e2e_priors: jnp.ndarray | None = None,  # (P, 2 * n_knots)
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Evaluate total cost and hard safety flag for a batch of knot vectors.

        Returns:
            Tuple ``(total_cost, is_safe)``, shapes ``(M,)`` and ``(M,)`` bool.
        """
        horizon = basis.shape[0]
        u_seq = decode_knots(knots_flat, basis, control_dim=2)  # (M, H, 2)
        u_clip = jnp.clip(u_seq, -1.0, 1.0)

        traj = jax.vmap(lambda seq: self.model.rollout(start, seq))(u_clip)  # (M, H, 6)
        pos = traj[..., :2]     # (M, H, 2)
        yaw = traj[..., 2]      # (M, H)
        vel = traj[..., 3]      # (M, H)
        acc = traj[..., 4]      # (M, H)
        steer = traj[..., 5]    # (M, H)

        # 3-disc truck footprint: (M, H, 3, 2)
        discs = self.model.footprint_centers(pos, yaw)

        # 1. Dynamic obstacle clearance: (M, H, 3, K)
        if self.obstacles.shape[0] > 0:
            obs_traj = self.obstacle_positions_over_horizon(horizon)  # (H, K, 2)
            dist = jnp.linalg.norm(
                discs[:, :, :, None, :] - obs_traj[None, :, None, :, :],
                axis=-1,
            )
            gaps = dist - (
                self.obstacle_radii[None, None, None, :] + self.model.disc_radius
            )
            min_obs_gap = jnp.min(gaps, axis=(1, 2, 3))  # (M,)
            penetration = jnp.maximum(-gaps, 0.0)
            intrusion = jnp.maximum(self.safe_margin - gaps, 0.0)
            coll_cost = (
                jnp.sum(penetration > 0.0, axis=(1, 2, 3)) * self.collision_weight
                + jnp.sum(penetration ** 2, axis=(1, 2, 3)) * self.collision_weight
            )
            margin_cost = jnp.sum(intrusion ** 2, axis=(1, 2, 3)) * self.margin_weight
        else:
            min_obs_gap = jnp.full((knots_flat.shape[0],), jnp.inf)
            coll_cost = jnp.zeros((knots_flat.shape[0],))
            margin_cost = jnp.zeros((knots_flat.shape[0],))

        # 2. Road corridor boundary (DAC): (M, H, 3)
        y_discs = discs[..., 1]
        r = self.model.disc_radius
        viol_lo = jnp.maximum(self.lane_y_min - (y_discs - r), 0.0)
        viol_hi = jnp.maximum((y_discs + r) - self.lane_y_max, 0.0)
        road_viol = viol_lo + viol_hi
        min_road_margin = jnp.min(
            jnp.minimum(
                y_discs - r - self.lane_y_min,
                self.lane_y_max - (y_discs + r),
            ),
            axis=(1, 2),
        )  # (M,)
        road_cost = (
            jnp.sum(road_viol > 0.0, axis=(1, 2)) * self.road_weight
            + jnp.sum(road_viol ** 2, axis=(1, 2)) * self.road_weight
        )

        # 3. Lateral acceleration rollover / comfort limit
        a_lat = jnp.abs(self.model.lateral_accel(vel, steer))
        lat_excess = jnp.maximum(a_lat - self.model.a_lat_max, 0.0)
        lat_cost = jnp.sum(lat_excess ** 2, axis=1) * self.lat_accel_weight

        # 4. Lane progress, speed, heading alignment, and comfort
        speed_cost = jnp.sum((vel - self.cruise_speed) ** 2, axis=1) * self.speed_weight
        lane_cost = jnp.sum((pos[..., 1] - self.target_lane_y) ** 2, axis=1) * self.lane_weight
        yaw_cost = jnp.sum(yaw ** 2, axis=1) * self.yaw_weight
        jerk = jnp.diff(acc, axis=1) / self.model.dt
        steer_rate = jnp.diff(steer, axis=1) / self.model.dt
        comfort_cost = (
            jnp.sum(jerk ** 2, axis=1) * 0.25
            + jnp.sum(steer_rate ** 2, axis=1) * 4.0
            + jnp.sum(u_clip ** 2, axis=(1, 2)) * 0.1
        ) * self.comfort_weight

        # 5. Box constraint on knots
        exceed = jnp.maximum(jnp.abs(knots_flat) - 1.0, 0.0)
        box_cost = jnp.sum(exceed ** 2, axis=1) * self.box_weight

        # 6. Lightweight E2E prior anchor (distance to nearest E2E prior mode)
        if e2e_priors is not None and e2e_priors.shape[0] > 0:
            diff_p = knots_flat[:, None, :] - e2e_priors[None, :, :]
            prior_dist = jnp.min(jnp.sum(diff_p * diff_p, axis=-1), axis=1)
            prior_cost = prior_dist * self.prior_weight
        else:
            prior_cost = jnp.zeros((knots_flat.shape[0],))

        total_cost = (
            coll_cost
            + margin_cost
            + road_cost
            + lat_cost
            + speed_cost
            + lane_cost
            + yaw_cost
            + comfort_cost
            + box_cost
            + prior_cost
        )
        is_safe = (min_obs_gap >= 0.0) & (min_road_margin >= 0.0)
        return total_cost, is_safe


jax.tree_util.register_dataclass(
    TruckScenario,
    data_fields=[
        "initial_state", "goal_x", "target_lane_y", "cruise_speed",
        "lane_y_min", "lane_y_max", "obstacles", "obstacle_radii",
        "obstacle_velocities", "safe_margin", "collision_weight",
        "margin_weight", "road_weight", "lat_accel_weight", "lane_weight",
        "speed_weight", "yaw_weight", "comfort_weight", "prior_weight",
        "box_weight",
    ],
    meta_fields=["model"],
)


# ---------------------------------------------------------------------------
# Simulated multimodal E2E prior generator & MRM safety seed
# ---------------------------------------------------------------------------


def _lane_tracking_controls(
    state: jnp.ndarray,
    model: TruckModel,
    horizon: int,
    target_y: float,
    target_v: float,
) -> jnp.ndarray:
    """Simple kinematic feedback rollout to synthesize a smooth prior mode."""

    def body(s: jnp.ndarray, _):
        py, yaw, v = s[1], s[2], s[3]
        a_des = jnp.clip(0.8 * (target_v - v), model.a_min, model.a_max)
        u0 = jnp.where(a_des >= 0.0, a_des / model.a_max, a_des / (-model.a_min))

        y_err = target_y - py
        desired_yaw = jnp.clip(0.12 * y_err, -0.35, 0.35)
        steer_des = jnp.clip(1.6 * (desired_yaw - yaw), -model.steer_max, model.steer_max)
        u1 = steer_des / model.steer_max

        u = jnp.clip(jnp.stack([u0, u1]), -1.0, 1.0)
        return model.step_state(s, u), u

    _, controls = jax.lax.scan(body, state, None, length=horizon)
    return controls  # (H, 2)


def mrm_brake_knots(
    state: jnp.ndarray,
    scenario: TruckScenario,
    basis: jnp.ndarray,
) -> jnp.ndarray:
    """Deterministic Minimum Risk Maneuver (MRM): stay in lane & brake hard."""
    horizon = basis.shape[0]
    cur_y = jnp.clip(
        state[1],
        scenario.lane_y_min + scenario.model.disc_radius + 0.3,
        scenario.lane_y_max - scenario.model.disc_radius - 0.3,
    )
    controls = _lane_tracking_controls(
        state, scenario.model, horizon, target_y=cur_y, target_v=0.0,
    )
    # Override longitudinal command to full braking while keeping lane steering.
    controls = controls.at[:, 0].set(-1.0)
    return jnp.clip(fit_knots(controls, basis), -1.0, 1.0)


@jax.jit
def generate_e2e_truck_priors(
    state: jnp.ndarray,
    scenario: TruckScenario,
    basis: jnp.ndarray,
    lane_width: float = 3.5,
) -> jnp.ndarray:
    """Synthesize 4 multimodal E2E prior knot sequences, shape ``(4, 2*n_knots)``.

    Modes:
    0. Keep target lane at cruise speed (nominal E2E mode).
    1. Left lane change / overtake (+lane_width).
    2. Right lane change (-lane_width).
    3. Gentle deceleration in current lane.
    """
    horizon = basis.shape[0]
    m = scenario.model
    y0 = scenario.target_lane_y
    v_cruise = scenario.cruise_speed

    modes = [
        _lane_tracking_controls(state, m, horizon, y0, v_cruise),
        _lane_tracking_controls(state, m, horizon, y0 + lane_width, v_cruise),
        _lane_tracking_controls(state, m, horizon, y0 - lane_width, v_cruise),
        _lane_tracking_controls(state, m, horizon, y0, 0.45 * v_cruise),
    ]
    controls = jnp.stack(modes, axis=0)  # (4, H, 2)
    return jnp.clip(fit_knots(controls, basis), -1.0, 1.0)


# ---------------------------------------------------------------------------
# Post-processors: Raw E2E, MPPI, OT-MPC (SCD)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TruckPlannerConfig:
    """Configuration for L4 truck spline-space post-processors."""

    horizon: int = 40
    n_knots: int = 8
    scd: SCDConfig = field(default_factory=SCDConfig)
    warm_start_ratio: float = 0.5
    enable_mrm_gate: bool = True

    @property
    def knot_dim(self) -> int:
        return 2 * self.n_knots


class TruckPlannerState(NamedTuple):
    """Carried spline-knot population across MPC frames."""

    knots: jnp.ndarray  # (N, 2 * n_knots)
    step: int


def _shift_knots(
    knots_flat: jnp.ndarray,
    basis: jnp.ndarray,
) -> jnp.ndarray:
    """Shift decoded controls left by 1 dt and re-fit spline knots."""
    u = decode_knots(knots_flat, basis, control_dim=2)  # (N, H, 2)
    u_shifted = jnp.concatenate([u[:, 1:, :], u[:, -1:, :]], axis=1)
    return jnp.clip(fit_knots(u_shifted, basis), -1.0, 1.0)


class RawE2EPriorPlanner:
    """Baseline: executes the best unrefined E2E prior mode directly."""

    def __init__(self, config: TruckPlannerConfig):
        self.config = config
        self.basis = make_bspline_basis(config.horizon, config.n_knots)
        self._plan = jax.jit(self._plan_impl)

    def reset(self, key: jax.Array, scenario: TruckScenario) -> TruckPlannerState:
        del key, scenario
        return TruckPlannerState(
            knots=jnp.zeros((1, self.config.knot_dim), dtype=jnp.float32),
            step=jnp.int32(0),
        )

    def plan(
        self,
        key: jax.Array,
        state: TruckPlannerState,
        scenario: TruckScenario,
        ego: jnp.ndarray,
        e2e_priors: jnp.ndarray,
    ) -> tuple[jnp.ndarray, TruckPlannerState, dict[str, jnp.ndarray]]:
        return self._plan(key, state, scenario, ego, e2e_priors)

    def _plan_impl(self, key, state, scenario, ego, e2e_priors):
        del key
        costs, is_safe = scenario.evaluate_knots(ego, e2e_priors, self.basis, e2e_priors)
        best = jnp.argmin(costs)
        best_knots = e2e_priors[best]
        u_seq = decode_knots(best_knots, self.basis, control_dim=2)
        u0 = jnp.clip(u_seq[0], -1.0, 1.0)
        info = {
            "best_cost": costs[best],
            "is_safe": is_safe[best],
            "mrm_triggered": jnp.asarray(False),
        }
        return u0, TruckPlannerState(knots=best_knots[None, :], step=state.step + 1), info


class MPPITruckPostProcessor:
    """Baseline: standard single-mean MPPI (``N=1``) post-processor in knot space."""

    def __init__(self, config: TruckPlannerConfig):
        self.config = config
        self.basis = make_bspline_basis(config.horizon, config.n_knots)
        self._plan = jax.jit(self._plan_impl)

    def reset(self, key: jax.Array, scenario: TruckScenario) -> TruckPlannerState:
        del key, scenario
        return TruckPlannerState(
            knots=jnp.zeros((1, self.config.knot_dim), dtype=jnp.float32),
            step=jnp.int32(0),
        )

    def plan(
        self,
        key: jax.Array,
        state: TruckPlannerState,
        scenario: TruckScenario,
        ego: jnp.ndarray,
        e2e_priors: jnp.ndarray,
    ) -> tuple[jnp.ndarray, TruckPlannerState, dict[str, jnp.ndarray]]:
        return self._plan(key, state, scenario, ego, e2e_priors)

    def _plan_impl(self, key, state, scenario, ego, e2e_priors):
        cfg = self.config.scd
        m = cfg.n_proposals
        d = self.config.knot_dim

        # Initialize from better of shifted previous mean or best E2E prior.
        shifted = _shift_knots(state.knots, self.basis)  # (1, d)
        init_cands = jnp.concatenate([shifted, e2e_priors], axis=0)
        init_costs, _ = scenario.evaluate_knots(ego, init_cands, self.basis, e2e_priors)
        mean = init_cands[jnp.argmin(init_costs)]  # (d,)

        for _ in range(cfg.n_iterations):
            key, sub = jax.random.split(key)
            noise = jax.random.normal(sub, (m, d))
            proposals = mean[None, :] + cfg.sigma * noise
            costs, _ = scenario.evaluate_knots(ego, proposals, self.basis, e2e_priors)
            shifted_c = costs - jnp.min(costs)
            w = jax.nn.softmax(-cfg.beta * shifted_c)  # (M,)
            mean = jnp.sum(w[:, None] * proposals, axis=0)

        mean = jnp.clip(mean, -1.0, 1.0)
        final_cost, final_safe = scenario.evaluate_knots(
            ego, mean[None, :], self.basis, e2e_priors,
        )
        mrm_knots = mrm_brake_knots(ego, scenario, self.basis)
        use_mrm = self.config.enable_mrm_gate & (~final_safe[0])
        chosen = jnp.where(use_mrm, mrm_knots, mean)

        u_seq = decode_knots(chosen, self.basis, control_dim=2)
        u0 = jnp.clip(u_seq[0], -1.0, 1.0)
        info = {
            "best_cost": final_cost[0],
            "is_safe": final_safe[0],
            "mrm_triggered": use_mrm,
        }
        return u0, TruckPlannerState(knots=mean[None, :], step=state.step + 1), info


class OTMPCTruckPostProcessor:
    """SCD OT-MPC (arXiv:2605.02147) post-processor for multimodal E2E priors.

    Each frame:
    1. Builds the ``N``-particle ensemble by blending shifted warm-start
       particles with fresh multimodal E2E priors and the MRM safety seed.
    2. Runs ``K`` iterations of Algorithm 2 (:func:`scd_step`) in B-spline
       knot space with E2E priors + MRM as Eq. (18) global anchors.
    3. Applies a fail-closed safety gate: picks the lowest-cost safe
       particle, falling back to deterministic MRM braking if none is safe.
    """

    def __init__(self, config: TruckPlannerConfig):
        self.config = config
        self.basis = make_bspline_basis(config.horizon, config.n_knots)
        self._plan = jax.jit(self._plan_impl)

    def reset(self, key: jax.Array, scenario: TruckScenario) -> TruckPlannerState:
        del key, scenario
        return TruckPlannerState(
            knots=jnp.zeros(
                (self.config.scd.n_particles, self.config.knot_dim),
                dtype=jnp.float32,
            ),
            step=jnp.int32(0),
        )

    def plan(
        self,
        key: jax.Array,
        state: TruckPlannerState,
        scenario: TruckScenario,
        ego: jnp.ndarray,
        e2e_priors: jnp.ndarray,
    ) -> tuple[jnp.ndarray, TruckPlannerState, dict[str, jnp.ndarray]]:
        return self._plan(key, state, scenario, ego, e2e_priors)

    def _plan_impl(self, key, state, scenario, ego, e2e_priors):
        cfg = self.config.scd
        n = cfg.n_particles

        mrm_knots = mrm_brake_knots(ego, scenario, self.basis)  # (d,)
        anchors = jnp.concatenate([e2e_priors, mrm_knots[None, :]], axis=0)  # (P+1, d)

        # Blend shifted warm-start particles with fresh E2E + MRM anchors.
        shifted = _shift_knots(state.knots, self.basis)  # (N, d)
        n_warm = int(round(self.config.warm_start_ratio * n))
        n_warm = max(0, min(n, n_warm))
        n_fresh = n - n_warm

        anchor_idx = jnp.arange(n_fresh) % anchors.shape[0]
        fresh = anchors[anchor_idx]
        # On step 0, seed all particles from anchors instead of zeros.
        all_anchors = anchors[jnp.arange(n) % anchors.shape[0]]
        blended = jnp.concatenate([shifted[:n_warm], fresh], axis=0)
        particles = jnp.where(state.step == 0, all_anchors, blended)

        def cost_fn(knots_batch: jnp.ndarray) -> jnp.ndarray:
            c, _ = scenario.evaluate_knots(ego, knots_batch, self.basis, e2e_priors)
            return c

        dual_f = None
        dual_g = None
        step_info: dict[str, jnp.ndarray] = {}
        for _ in range(cfg.n_iterations):
            key, sub = jax.random.split(key)
            particles, dual_f, dual_g, step_info = scd_step(
                sub,
                particles,
                cost_fn,
                cfg,
                global_anchors=anchors,
                dual_f_init=dual_f,
                dual_g_init=dual_g,
            )

        particles = jnp.clip(particles, -1.0, 1.0)
        costs, is_safe = scenario.evaluate_knots(ego, particles, self.basis, e2e_priors)

        # Fail-closed safety gate: prefer lowest-cost safe particle.
        safe_costs = jnp.where(is_safe, costs, jnp.inf)
        any_safe = jnp.any(is_safe)
        best_safe_idx = jnp.argmin(safe_costs)
        best_any_idx = jnp.argmin(costs)

        best_idx = jnp.where(any_safe, best_safe_idx, best_any_idx)
        use_mrm = self.config.enable_mrm_gate & (~any_safe)
        chosen = jnp.where(use_mrm, mrm_knots, particles[best_idx])

        u_seq = decode_knots(chosen, self.basis, control_dim=2)
        u0 = jnp.clip(u_seq[0], -1.0, 1.0)
        info = {
            "best_cost": costs[best_idx],
            "is_safe": any_safe,
            "mrm_triggered": use_mrm,
            "coupling_ess": step_info.get("coupling_ess", jnp.asarray(0.0)),
        }
        return u0, TruckPlannerState(knots=particles, step=state.step + 1), info


# ---------------------------------------------------------------------------
# Closed-loop truck evaluation
# ---------------------------------------------------------------------------


class TruckRolloutResult(NamedTuple):
    """Outcome of a closed-loop L4 truck simulation."""

    states: jnp.ndarray               # (T, 6)
    controls: jnp.ndarray             # (T, 2)
    gaps: jnp.ndarray                 # (T,)
    road_margins: jnp.ndarray         # (T,)
    lat_accels: jnp.ndarray           # (T,)
    times_ms: jnp.ndarray             # (T,)
    final_state: jnp.ndarray          # (6,)
    reached: bool
    collided: bool
    road_violated: bool
    mrm_frames: int
    obstacle_positions: jnp.ndarray   # (T, K, 2)


def run_truck_closed_loop(
    planner,
    scenario: TruckScenario,
    key: jax.Array,
    max_frames: int = 120,
) -> TruckRolloutResult:
    """Run closed-loop L4 truck post-processing simulation."""
    import time

    cur_scen = scenario
    state = planner.reset(key, cur_scen)
    ego = cur_scen.initial_state
    basis = planner.basis

    states, controls, gaps, road_margins, lat_accels, times, obs_hist = (
        [], [], [], [], [], [], [],
    )
    reached = False
    collided = False
    road_violated = False
    mrm_frames = 0

    for _ in range(max_frames):
        key, sub = jax.random.split(key)
        e2e_priors = generate_e2e_truck_priors(ego, cur_scen, basis)

        t0 = time.perf_counter()
        u0, state, info = planner.plan(sub, state, cur_scen, ego, e2e_priors)
        u0 = jax.block_until_ready(u0)
        times.append((time.perf_counter() - t0) * 1e3)

        u0 = jnp.clip(u0, -1.0, 1.0)
        gap = cur_scen.swept_min_gap(ego, u0)
        rm = cur_scen.road_margin(ego)
        a_lat = jnp.abs(cur_scen.model.lateral_accel(ego[3], ego[5]))

        states.append(ego)
        controls.append(u0)
        gaps.append(gap)
        road_margins.append(rm)
        lat_accels.append(a_lat)
        obs_hist.append(cur_scen.obstacles)
        if bool(info.get("mrm_triggered", False)):
            mrm_frames += 1

        if float(gap) < 0.0:
            collided = True
            break
        if float(rm) < 0.0:
            road_violated = True

        ego = cur_scen.model.step_state(ego, u0)
        cur_scen = cur_scen.advance_obstacles()
        if float(ego[0]) >= cur_scen.goal_x:
            reached = True
            break

    return TruckRolloutResult(
        states=jnp.stack(states),
        controls=jnp.stack(controls),
        gaps=jnp.stack(gaps),
        road_margins=jnp.stack(road_margins),
        lat_accels=jnp.stack(lat_accels),
        times_ms=jnp.asarray(times),
        final_state=ego,
        reached=reached,
        collided=collided,
        road_violated=road_violated,
        mrm_frames=mrm_frames,
        obstacle_positions=jnp.stack(obs_hist),
    )


# ---------------------------------------------------------------------------
# L4 Truck benchmark scenarios
# ---------------------------------------------------------------------------


def slow_lead_overtake_scenario() -> TruckScenario:
    """Slow truck ahead + adjacent right-lane blocker; left overtake is open."""
    return TruckScenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 11.0, 0.0, 0.0]),
        goal_x=90.0,
        target_lane_y=0.0,
        cruise_speed=12.0,
        lane_y_min=-5.5,
        lane_y_max=5.5,
        obstacles=jnp.array([
            [24.0, 0.0],    # slow lead truck in ego lane
            [30.0, -3.5],   # adjacent right-lane vehicle blocking right pass
            [62.0, 3.4],    # distant left-lane vehicle requiring timely return
        ]),
        obstacle_radii=jnp.array([1.4, 1.3, 1.3]),
        obstacle_velocities=jnp.array([
            [4.5, 0.0],
            [7.0, 0.0],
            [6.0, 0.0],
        ]),
    )


def cut_in_avoidance_scenario() -> TruckScenario:
    """Adjacent vehicle cuts aggressively into ego lane; E2E nominal collides."""
    return TruckScenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 11.5, 0.0, 0.0]),
        goal_x=90.0,
        target_lane_y=0.0,
        cruise_speed=12.0,
        lane_y_min=-5.5,
        lane_y_max=5.5,
        obstacles=jnp.array([
            [20.0, 3.4],    # aggressive cut-in from left lane
            [48.0, -0.2],   # slower downstream vehicle in center lane
            [52.0, 3.5],    # left-lane vehicle alongside downstream vehicle
        ]),
        obstacle_radii=jnp.array([1.3, 1.4, 1.3]),
        obstacle_velocities=jnp.array([
            [6.0, -1.1],
            [5.5, 0.0],
            [6.5, 0.0],
        ]),
    )


def tight_workzone_scenario() -> TruckScenario:
    """Workzone cones narrow the corridor and force an S-bend around a stalled hazard."""
    return TruckScenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0]),
        goal_x=90.0,
        target_lane_y=0.0,
        cruise_speed=10.5,
        lane_y_min=-5.5,
        lane_y_max=5.5,
        obstacles=jnp.array([
            [22.0, 0.0],    # stalled vehicle dead center
            [42.0, 3.2],    # left workzone barrier
            [42.0, -3.4],   # right workzone barrier
            [64.0, -0.3],   # moving service truck ahead
        ]),
        obstacle_radii=jnp.array([1.4, 1.2, 1.2, 1.3]),
        obstacle_velocities=jnp.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [4.0, 0.0],
        ]),
    )


TRUCK_SCENARIOS: dict[str, Callable[[], TruckScenario]] = {
    "overtake": slow_lead_overtake_scenario,
    "cut_in": cut_in_avoidance_scenario,
    "workzone": tight_workzone_scenario,
}

__all__ = [
    "MPPITruckPostProcessor",
    "OTMPCTruckPostProcessor",
    "RawE2EPriorPlanner",
    "TRUCK_SCENARIOS",
    "TruckModel",
    "TruckPlannerConfig",
    "TruckPlannerState",
    "TruckRolloutResult",
    "TruckScenario",
    "cut_in_avoidance_scenario",
    "generate_e2e_truck_priors",
    "mrm_brake_knots",
    "run_truck_closed_loop",
    "slow_lead_overtake_scenario",
    "tight_workzone_scenario",
]

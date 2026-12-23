"""L4 49t Articulated Tractor-Trailer kinematics, corridor, and E2E post-processing.

Matches the ``articulated_truck_49t_v1`` vehicle specification and RK4
trailer heading propagation used in ``planning_rollout_runner``:

* 7D state ``(px, py, yaw_tractor, v, a, steer, yaw_trailer)`` in the
  ``tractor_rear_axle`` reference frame.
* First-order braking lag (``brake_lag_tau=0.35 s``), jerk & steer-rate
  limits, and 4-stage RK4 trailer yaw integration with hitch offset.
* 8-disc combined body envelope: 3 tractor discs (3.056 m envelope width)
  + 5 trailer discs (13.0 m x 2.55 m semi-trailer) for exact inner-wheel
  off-tracking (内轮差) and jackknife (``|hitch| <= 65 deg``) checks.
* Two-stage E2E waypoint adapter (:func:`waypoints_to_knots`) bridging
  tractor-only E2E outputs (e.g. FlowDrive ``8 x 0.5 s`` or PlanTF
  ``50 x 0.1 s`` with ``includes_trailer_path_optimizer=false``) into
  B-spline knots for trailer-aware OT-MPC (SCD, arXiv:2605.02147) refinement.
"""

from __future__ import annotations

import math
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


def wrap_angle(angle: jnp.ndarray) -> jnp.ndarray:
    """Wrap angle(s) into ``(-pi, pi]``."""
    return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


# ---------------------------------------------------------------------------
# 49t Articulated Tractor-Trailer model (7D state, RK4 trailer yaw)
# ---------------------------------------------------------------------------


class TruckModel(NamedTuple):
    """49t ``robotruck`` articulated tractor + 13m semi-trailer kinematic model.

    Defaults match the real vehicle configuration ``vehicle_param.yaml``
    (``vehicle_type: "robotruck"``):

    * Tractor: length 7.5 m = 1.521 (front) + 4.475 (wheelbase) + 1.504 (rear),
      envelope width 3.056 m, coupling 0.326 m *ahead* of rear axle
      (``hitch_offset = -0.326`` with aft-positive convention).
    * Trailer: length 13.0 m = 1.355 (front-to-kingpin) + 8.095 (wheelbase)
      + 3.55 (rear overhang), width 2.55 m.
    * Steering: ratio 24.5, max wheel angle ``1000 deg / 24.5 = 0.712 rad``,
      steering lag ``dead_time + rise_time = 0.27 s``.

    State is ``(px, py, yaw_tractor, v, a, steer, yaw_trailer)``, shape ``(7,)``.
    Control is normalized ``(a_cmd, steer_cmd) in [-1, 1]^2``.
    """

    tractor_length: float = 7.5
    tractor_width: float = 3.056         # vehicle_width (envelope incl. mirrors)
    tractor_wheelbase: float = 4.475     # wheelbase
    tractor_rear_overhang: float = 1.504
    hitch_offset: float = -0.326         # hitch_to_rear_axle (aft positive; -0.326 = ahead)
    trailer_length: float = 13.0
    trailer_width: float = 2.55
    trailer_wheelbase: float = 8.095
    trailer_rear_overhang: float = 3.55
    dt: float = 0.1
    v_min: float = 0.0
    v_max: float = 22.2                  # 80 km/h highway cap
    a_min: float = -4.0
    a_max: float = 1.5
    steer_max: float = math.radians(1000.0 / 24.5)  # ~0.712 rad (40.8 deg)
    jerk_max: float = 2.5
    steer_rate_max: float = 0.35
    brake_lag_tau: float = 0.35
    steer_lag_tau: float = 0.27          # dead_time (0.1) + rise_time (0.17)
    max_hitch_angle: float = math.radians(65.0)
    a_lat_max: float = 2.0               # loaded heavy-truck comfort/rollover guard

    @property
    def tractor_disc_radius(self) -> float:
        return 0.5 * self.tractor_width

    @property
    def trailer_disc_radius(self) -> float:
        return 0.5 * self.trailer_width

    @property
    def disc_radii(self) -> jnp.ndarray:
        """Radii of all 8 envelope discs (3 tractor + 5 trailer), shape ``(8,)``."""
        return jnp.array(
            [self.tractor_disc_radius] * 3 + [self.trailer_disc_radius] * 5,
            dtype=jnp.float32,
        )

    @property
    def tractor_disc_offsets(self) -> jnp.ndarray:
        """Longitudinal offsets of 3 tractor discs from rear axle, shape ``(3,)``."""
        lo = -self.tractor_rear_overhang + self.tractor_disc_radius
        hi = self.tractor_length - self.tractor_rear_overhang - self.tractor_disc_radius
        return jnp.linspace(lo, hi, 3, dtype=jnp.float32)

    @property
    def trailer_disc_offsets(self) -> jnp.ndarray:
        """Longitudinal offsets of 5 trailer discs from trailer center, shape ``(5,)``."""
        half_span = 0.5 * self.trailer_length - self.trailer_disc_radius
        return jnp.linspace(-half_span, half_span, 5, dtype=jnp.float32)

    @property
    def kingpin_to_trailer_center(self) -> float:
        """Distance from fifth-wheel kingpin back to trailer geometric center."""
        return self.trailer_wheelbase - 0.5 * self.trailer_length + self.trailer_rear_overhang

    def trailer_center(
        self,
        tractor_pos: jnp.ndarray,   # (..., 2)
        yaw_tractor: jnp.ndarray,   # (...,)
        yaw_trailer: jnp.ndarray,   # (...,)
    ) -> jnp.ndarray:               # (..., 2)
        """Trailer geometric center matching ``compute_trailer_center_pose``."""
        hitch_x = tractor_pos[..., 0] - self.hitch_offset * jnp.cos(yaw_tractor)
        hitch_y = tractor_pos[..., 1] - self.hitch_offset * jnp.sin(yaw_tractor)
        d_c = self.kingpin_to_trailer_center
        cx = hitch_x - d_c * jnp.cos(yaw_trailer)
        cy = hitch_y - d_c * jnp.sin(yaw_trailer)
        return jnp.stack([cx, cy], axis=-1)

    def footprint_centers(
        self,
        tractor_pos: jnp.ndarray,   # (..., 2)
        yaw_tractor: jnp.ndarray,   # (...,)
        yaw_trailer: jnp.ndarray,   # (...,)
    ) -> jnp.ndarray:               # (..., 8, 2)
        """Compute all 8 disc centers (3 tractor + 5 trailer)."""
        c1, s1 = jnp.cos(yaw_tractor)[..., None], jnp.sin(yaw_tractor)[..., None]
        off1 = self.tractor_disc_offsets  # (3,)
        tractor_discs = jnp.stack(
            [tractor_pos[..., 0:1] + c1 * off1, tractor_pos[..., 1:2] + s1 * off1],
            axis=-1,
        )  # (..., 3, 2)

        tr_center = self.trailer_center(tractor_pos, yaw_tractor, yaw_trailer)
        c2, s2 = jnp.cos(yaw_trailer)[..., None], jnp.sin(yaw_trailer)[..., None]
        off2 = self.trailer_disc_offsets  # (5,)
        trailer_discs = jnp.stack(
            [tr_center[..., 0:1] + c2 * off2, tr_center[..., 1:2] + s2 * off2],
            axis=-1,
        )  # (..., 5, 2)

        return jnp.concatenate([tractor_discs, trailer_discs], axis=-2)

    def lateral_accel(self, v: jnp.ndarray, steer: jnp.ndarray) -> jnp.ndarray:
        """Tractor instantaneous lateral acceleration ``v^2 * tan(steer) / L1``."""
        return (v * v) * jnp.tan(steer) / self.tractor_wheelbase

    def step_trailer_heading_rk4(
        self,
        yaw1_start: jnp.ndarray,
        yaw1_end: jnp.ndarray,
        yaw2: jnp.ndarray,
        v_avg: jnp.ndarray,
    ) -> jnp.ndarray:
        """RK4 integration of trailer yaw with hitch offset ``d``.

        ``theta2_dot = (v / L2) * sin(theta1 - theta2)
                       - (d / L2) * omega1 * cos(theta1 - theta2)``
        """
        dt = self.dt
        dtheta1 = wrap_angle(yaw1_end - yaw1_start)
        omega1 = dtheta1 / dt
        inv_l2 = 1.0 / self.trailer_wheelbase
        d_over_l2 = self.hitch_offset * inv_l2

        def deriv(tau_frac: float, th2: jnp.ndarray) -> jnp.ndarray:
            th1 = yaw1_start + tau_frac * dtheta1
            hitch = th1 - th2
            return v_avg * inv_l2 * jnp.sin(hitch) - d_over_l2 * omega1 * jnp.cos(hitch)

        k1 = deriv(0.0, yaw2)
        k2 = deriv(0.5, yaw2 + 0.5 * dt * k1)
        k3 = deriv(0.5, yaw2 + 0.5 * dt * k2)
        k4 = deriv(1.0, yaw2 + dt * k3)
        return wrap_angle(yaw2 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

    def step_state(
        self,
        state: jnp.ndarray,     # (7,)
        u_norm: jnp.ndarray,    # (2,)
    ) -> jnp.ndarray:           # (7,)
        """Advance articulated tractor-trailer state by one ``dt``."""
        u = jnp.clip(u_norm, -1.0, 1.0)
        px, py, yaw1, v, a, steer, yaw2 = (
            state[0], state[1], state[2], state[3], state[4], state[5], state[6],
        )

        a_cmd = jnp.where(u[0] >= 0.0, u[0] * self.a_max, u[0] * (-self.a_min))
        # First-order braking lag when decelerating; jerk limit otherwise.
        alpha_lag = self.dt / (self.brake_lag_tau + self.dt)
        a_brake = a + alpha_lag * (a_cmd - a)
        a_accel = a + jnp.clip(
            a_cmd - a, -self.jerk_max * self.dt, self.jerk_max * self.dt,
        )
        a_next = jnp.clip(
            jnp.where(a_cmd < a, a_brake, a_accel), self.a_min, self.a_max,
        )

        steer_cmd = u[1] * self.steer_max
        # First-order steering lag (dead_time + rise_time) combined with rate limit.
        alpha_steer = self.dt / (self.steer_lag_tau + self.dt)
        steer_lagged = steer + alpha_steer * (steer_cmd - steer)
        dsteer = jnp.clip(
            steer_lagged - steer,
            -self.steer_rate_max * self.dt,
            self.steer_rate_max * self.dt,
        )
        steer_next = jnp.clip(steer + dsteer, -self.steer_max, self.steer_max)

        v_next = jnp.clip(v + self.dt * a_next, self.v_min, self.v_max)
        px_next = px + self.dt * v_next * jnp.cos(yaw1)
        py_next = py + self.dt * v_next * jnp.sin(yaw1)
        yaw1_next = wrap_angle(
            yaw1 + self.dt * v_next / self.tractor_wheelbase * jnp.tan(steer_next),
        )
        yaw2_next = self.step_trailer_heading_rk4(
            yaw1, yaw1_next, yaw2, 0.5 * (v + v_next),
        )

        return jnp.stack([px_next, py_next, yaw1_next, v_next, a_next, steer_next, yaw2_next])

    def rollout(
        self,
        state: jnp.ndarray,     # (7,)
        u_norm: jnp.ndarray,    # (H, 2)
    ) -> jnp.ndarray:           # (H, 7)
        """Roll out a control sequence via ``jax.lax.scan``."""

        def body(s: jnp.ndarray, u: jnp.ndarray):
            s = self.step_state(s, u)
            return s, s

        _, traj = jax.lax.scan(body, state, u_norm)
        return traj


# ---------------------------------------------------------------------------
# Road & obstacle scenario (8-disc tractor + trailer safety)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TruckScenario:
    """Highway / arterial L4 articulated-truck scenario with corridor and traffic."""

    initial_state: jnp.ndarray
    goal_x: float = 95.0
    target_lane_y: float = 0.0
    cruise_speed: float = 12.0
    lane_y_min: float = -5.75
    lane_y_max: float = 5.75
    obstacles: jnp.ndarray = field(
        default_factory=lambda: jnp.zeros((0, 2), dtype=jnp.float32),
    )
    obstacle_radii: jnp.ndarray = field(
        default_factory=lambda: jnp.zeros((0,), dtype=jnp.float32),
    )
    obstacle_velocities: jnp.ndarray | None = None
    obstacle_yaws: jnp.ndarray | None = None
    obstacle_sizes: jnp.ndarray | None = None   # (K, 2) -> [length, width] for exact OBB
    map_sdf_grid: jnp.ndarray | None = None     # (Nx, Ny) signed dist to drivable area (>0 inside)
    map_sdf_origin: jnp.ndarray | None = None   # (2,) [x_min, y_min] in Ego-Local frame
    map_sdf_res: float = 0.5                    # grid cell size in meters
    model: TruckModel = TruckModel()
    safe_margin: float = 0.75
    collision_weight: float = 8000.0
    margin_weight: float = 250.0
    road_weight: float = 4000.0
    hitch_weight: float = 3000.0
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
        t = (
            jnp.arange(1, horizon + 1, dtype=self.obstacles.dtype)
            * self.model.dt
        )[:, None, None]
        return self.obstacles[None, :, :] + t * self.resolved_velocities[None, :, :]

    def _sample_map_sdf(self, xy: jnp.ndarray) -> jnp.ndarray:
        """Bilinearly sample Ego-Local ``map_sdf_grid`` at arbitrary ``(..., 2)`` points."""
        assert self.map_sdf_grid is not None and self.map_sdf_origin is not None
        gx = (xy[..., 0] - self.map_sdf_origin[0]) / self.map_sdf_res
        gy = (xy[..., 1] - self.map_sdf_origin[1]) / self.map_sdf_res
        nx, ny = self.map_sdf_grid.shape
        gx_c = jnp.clip(gx, 0.0, nx - 1.001)
        gy_c = jnp.clip(gy, 0.0, ny - 1.001)
        ix0 = jnp.floor(gx_c).astype(jnp.int32)
        iy0 = jnp.floor(gy_c).astype(jnp.int32)
        ix1 = jnp.minimum(ix0 + 1, nx - 1)
        iy1 = jnp.minimum(iy0 + 1, ny - 1)
        fx = gx_c - ix0
        fy = gy_c - iy0
        v00 = self.map_sdf_grid[ix0, iy0]
        v10 = self.map_sdf_grid[ix1, iy0]
        v01 = self.map_sdf_grid[ix0, iy1]
        v11 = self.map_sdf_grid[ix1, iy1]
        return (
            (1.0 - fx) * (1.0 - fy) * v00
            + fx * (1.0 - fy) * v10
            + (1.0 - fx) * fy * v01
            + fx * fy * v11
        )

    def road_margin(self, state: jnp.ndarray) -> jnp.ndarray:
        """Minimum signed margin from all 8 tractor+trailer discs to road edges."""
        discs = self.model.footprint_centers(state[:2], state[2], state[6])  # (8, 2)
        radii = self.model.disc_radii  # (8,)
        if self.map_sdf_grid is not None and self.map_sdf_origin is not None:
            return jnp.min(self._sample_map_sdf(discs) - radii)
        y_discs = discs[:, 1]
        margin_lo = y_discs - radii - self.lane_y_min
        margin_hi = self.lane_y_max - (y_discs + radii)
        return jnp.min(jnp.minimum(margin_lo, margin_hi))

    def swept_min_gap(
        self,
        state: jnp.ndarray,
        u_norm: jnp.ndarray,
        n_substeps: int = 5,
    ) -> jnp.ndarray:
        """Minimum swept 8-disc (tractor+trailer) clearance against moving obstacles."""
        t_gap, tr_gap = self.swept_tractor_trailer_gaps(state, u_norm, n_substeps=n_substeps)
        return jnp.minimum(t_gap, tr_gap)

    def swept_tractor_trailer_gaps(
        self,
        state: jnp.ndarray,
        u_norm: jnp.ndarray,
        n_substeps: int = 5,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Separate minimum swept clearances for tractor (3 discs) and trailer (5 discs)."""
        if self.obstacles.shape[0] == 0:
            inf = jnp.asarray(jnp.inf)
            return inf, inf
        nxt = self.model.step_state(state, u_norm)
        s = jnp.linspace(0.0, 1.0, n_substeps + 2)  # (S,)
        pos = state[:2] + s[:, None] * (nxt[:2] - state[:2])  # (S, 2)
        yaw1 = state[2] + s * wrap_angle(nxt[2] - state[2])   # (S,)
        yaw2 = state[6] + s * wrap_angle(nxt[6] - state[6])   # (S,)
        discs = self.model.footprint_centers(pos, yaw1, yaw2)  # (S, 8, 2)
        obs = (
            self.obstacles[None, :, :]
            + (s * self.model.dt)[:, None, None]
            * self.resolved_velocities[None, :, :]
        )  # (S, K, 2)
        diff = discs[:, :, None, :] - obs[:, None, :, :]  # (S, 8, K, 2)
        if self.obstacle_sizes is not None and self.obstacle_yaws is not None:
            c_o = jnp.cos(self.obstacle_yaws)[None, None, :]  # (1, 1, K)
            s_o = jnp.sin(self.obstacle_yaws)[None, None, :]
            lx = diff[..., 0] * c_o + diff[..., 1] * s_o
            ly = -diff[..., 0] * s_o + diff[..., 1] * c_o
            hx = 0.5 * self.obstacle_sizes[None, None, :, 0]
            hy = 0.5 * self.obstacle_sizes[None, None, :, 1]
            qx = jnp.abs(lx) - hx
            qy = jnp.abs(ly) - hy
            outside = jnp.hypot(jnp.maximum(qx, 0.0), jnp.maximum(qy, 0.0))
            inside = jnp.minimum(jnp.maximum(qx, qy), 0.0)
            gaps = (outside + inside) - self.model.disc_radii[None, :, None]
        else:
            dist = jnp.linalg.norm(diff, axis=-1)  # (S, 8, K)
            radii = self.model.disc_radii[None, :, None] + self.obstacle_radii[None, None, :]
            gaps = dist - radii
        return jnp.min(gaps[:, :3, :]), jnp.min(gaps[:, 3:, :])

    def evaluate_knots(
        self,
        start: jnp.ndarray,             # (7,)
        knots_flat: jnp.ndarray,        # (M, 2 * n_knots)
        basis: jnp.ndarray,             # (H, n_knots)
        e2e_priors: jnp.ndarray | None = None,  # (P, 2 * n_knots)
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Evaluate total cost and hard safety flag for a batch of knot vectors."""
        horizon = basis.shape[0]
        u_seq = decode_knots(knots_flat, basis, control_dim=2)  # (M, H, 2)
        u_clip = jnp.clip(u_seq, -1.0, 1.0)

        traj = jax.vmap(lambda seq: self.model.rollout(start, seq))(u_clip)  # (M, H, 7)
        pos = traj[..., :2]     # (M, H, 2)
        yaw1 = traj[..., 2]     # (M, H)
        vel = traj[..., 3]      # (M, H)
        acc = traj[..., 4]      # (M, H)
        steer = traj[..., 5]    # (M, H)
        yaw2 = traj[..., 6]     # (M, H)

        # 8-disc tractor + 13m trailer footprint: (M, H, 8, 2)
        discs = self.model.footprint_centers(pos, yaw1, yaw2)
        disc_r = self.model.disc_radii  # (8,)

        # 1. Dynamic obstacle clearance across all 8 discs: (M, H, 8, K)
        if self.obstacles.shape[0] > 0:
            obs_traj = self.obstacle_positions_over_horizon(horizon)  # (H, K, 2)
            diff = discs[:, :, :, None, :] - obs_traj[None, :, None, :, :]  # (M, H, 8, K, 2)
            if self.obstacle_sizes is not None and self.obstacle_yaws is not None:
                # Exact point-to-OBB signed distance minus ego disc radius.
                c_o = jnp.cos(self.obstacle_yaws)[None, None, None, :]  # (1, 1, 1, K)
                s_o = jnp.sin(self.obstacle_yaws)[None, None, None, :]
                lx = diff[..., 0] * c_o + diff[..., 1] * s_o
                ly = -diff[..., 0] * s_o + diff[..., 1] * c_o
                hx = 0.5 * self.obstacle_sizes[None, None, None, :, 0]
                hy = 0.5 * self.obstacle_sizes[None, None, None, :, 1]
                qx = jnp.abs(lx) - hx
                qy = jnp.abs(ly) - hy
                outside = jnp.hypot(jnp.maximum(qx, 0.0), jnp.maximum(qy, 0.0))
                inside = jnp.minimum(jnp.maximum(qx, qy), 0.0)
                gaps = (outside + inside) - disc_r[None, None, :, None]
            else:
                dist = jnp.linalg.norm(diff, axis=-1)
                gaps = dist - (
                    self.obstacle_radii[None, None, None, :] + disc_r[None, None, :, None]
                )
            min_obs_gap = jnp.min(gaps, axis=(1, 2, 3))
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

        # 2. Road corridor boundary (DAC): real 2D Map SDF grid if available,
        # otherwise straight corridor bounds across all 8 tractor + trailer discs.
        if self.map_sdf_grid is not None and self.map_sdf_origin is not None:
            # Bilinear interpolation of Ego-Local drivable-area SDF across all 8 discs.
            # Positive = inside drivable area, negative = outside drivable area.
            sdf_discs = self._sample_map_sdf(discs) - disc_r[None, None, :]  # (M, H, 8)
            road_viol = jnp.maximum(-sdf_discs, 0.0)
            min_road_margin = jnp.min(sdf_discs, axis=(1, 2))  # (M,)
            road_cost = (
                jnp.sum(road_viol > 0.0, axis=(1, 2)) * self.road_weight
                + jnp.sum(road_viol ** 2, axis=(1, 2)) * self.road_weight
            )
        else:
            y_discs = discs[..., 1]  # (M, H, 8)
            r_b = disc_r[None, None, :]
            viol_lo = jnp.maximum(self.lane_y_min - (y_discs - r_b), 0.0)
            viol_hi = jnp.maximum((y_discs + r_b) - self.lane_y_max, 0.0)
            road_viol = viol_lo + viol_hi
            min_road_margin = jnp.min(
                jnp.minimum(
                    y_discs - r_b - self.lane_y_min,
                    self.lane_y_max - (y_discs + r_b),
                ),
                axis=(1, 2),
            )
            road_cost = (
                jnp.sum(road_viol > 0.0, axis=(1, 2)) * self.road_weight
                + jnp.sum(road_viol ** 2, axis=(1, 2)) * self.road_weight
            )

        # 3. Jackknife hitch-angle limit (|yaw_tractor - yaw_trailer| <= 65 deg)
        hitch_abs = jnp.abs(wrap_angle(yaw1 - yaw2))  # (M, H)
        max_hitch = jnp.max(hitch_abs, axis=1)
        hitch_excess = jnp.maximum(hitch_abs - self.model.max_hitch_angle, 0.0)
        hitch_cost = (
            jnp.sum(hitch_excess > 0.0, axis=1) * self.hitch_weight
            + jnp.sum(hitch_excess ** 2, axis=1) * self.hitch_weight
        )

        # 4. Lateral acceleration rollover / comfort limit
        a_lat = jnp.abs(self.model.lateral_accel(vel, steer))
        lat_excess = jnp.maximum(a_lat - self.model.a_lat_max, 0.0)
        lat_cost = jnp.sum(lat_excess ** 2, axis=1) * self.lat_accel_weight

        # 5. Lane progress, speed, heading alignment (tractor + trailer), comfort
        speed_cost = jnp.sum((vel - self.cruise_speed) ** 2, axis=1) * self.speed_weight
        lane_cost = jnp.sum((pos[..., 1] - self.target_lane_y) ** 2, axis=1) * self.lane_weight
        yaw_cost = (
            jnp.sum(yaw1 ** 2, axis=1) + 0.5 * jnp.sum(yaw2 ** 2, axis=1)
        ) * self.yaw_weight
        jerk = jnp.diff(acc, axis=1) / self.model.dt
        steer_rate = jnp.diff(steer, axis=1) / self.model.dt
        comfort_cost = (
            jnp.sum(jerk ** 2, axis=1) * 0.25
            + jnp.sum(steer_rate ** 2, axis=1) * 4.0
            + jnp.sum(u_clip ** 2, axis=(1, 2)) * 0.1
        ) * self.comfort_weight

        # 6. Box constraint on knots
        exceed = jnp.maximum(jnp.abs(knots_flat) - 1.0, 0.0)
        box_cost = jnp.sum(exceed ** 2, axis=1) * self.box_weight

        # 7. Lightweight E2E prior anchor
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
            + hitch_cost
            + lat_cost
            + speed_cost
            + lane_cost
            + yaw_cost
            + comfort_cost
            + box_cost
            + prior_cost
        )
        is_safe = (
            (min_obs_gap >= 0.0)
            & (min_road_margin >= 0.0)
            & (max_hitch <= self.model.max_hitch_angle)
        )
        return total_cost, is_safe


jax.tree_util.register_dataclass(
    TruckScenario,
    data_fields=[
        "initial_state", "goal_x", "target_lane_y", "cruise_speed",
        "lane_y_min", "lane_y_max", "obstacles", "obstacle_radii",
        "obstacle_velocities", "obstacle_yaws", "obstacle_sizes",
        "map_sdf_grid", "map_sdf_origin",
        "safe_margin", "collision_weight",
        "margin_weight", "road_weight", "hitch_weight", "lat_accel_weight",
        "lane_weight", "speed_weight", "yaw_weight", "comfort_weight",
        "prior_weight", "box_weight",
    ],
    meta_fields=["model", "map_sdf_res"],
)


# ---------------------------------------------------------------------------
# Two-stage E2E waypoint adapter & prior synthesis
# ---------------------------------------------------------------------------


@jax.jit
def waypoints_to_knots(
    state: jnp.ndarray,            # (7,)
    waypoints_enu: jnp.ndarray,    # (K, T_wp, 4) -> (x, y, theta, speed)
    rel_times_s: jnp.ndarray,      # (T_wp,) e.g. [0.5, 1.0, ..., 4.0] or [0.1, ..., 5.0]
    model: TruckModel,
    basis: jnp.ndarray,            # (H, n_knots)
) -> jnp.ndarray:                  # (K, 2 * n_knots)
    """Convert two-stage E2E tractor waypoints into B-spline control knots.

    Compatible with both FlowDrive Guard (``8 x 0.5 s``) and PlanTF Truck
    (``50 x 0.1 s``) ENU ``(x, y, theta, speed)`` outputs.  Interpolates
    each mode onto the planner horizon and tracks it with a pure-pursuit
    kinematic tracker so the resulting knots respect tractor dynamics.
    """
    horizon = basis.shape[0]
    t_eval = jnp.arange(1, horizon + 1, dtype=jnp.float32) * model.dt  # (H,)

    def track_one(wp: jnp.ndarray) -> jnp.ndarray:
        # Interpolate (x, y, speed) onto t_eval.
        t_src = jnp.concatenate([jnp.array([0.0], dtype=jnp.float32), rel_times_s])
        x_src = jnp.concatenate([state[0:1], wp[:, 0]])
        y_src = jnp.concatenate([state[1:2], wp[:, 1]])
        v_src = jnp.concatenate([state[3:4], wp[:, 3]])

        ref_x = jnp.interp(t_eval + 0.8, t_src, x_src)
        ref_y = jnp.interp(t_eval + 0.8, t_src, y_src)
        ref_v = jnp.interp(t_eval, t_src, v_src)
        refs = jnp.stack([ref_x, ref_y, ref_v], axis=-1)  # (H, 3)

        def body(s: jnp.ndarray, ref: jnp.ndarray):
            px, py, yaw1, v = s[0], s[1], s[2], s[3]
            a_des = jnp.clip(0.9 * (ref[2] - v), model.a_min, model.a_max)
            u0 = jnp.where(a_des >= 0.0, a_des / model.a_max, a_des / (-model.a_min))

            # Pure-pursuit heading toward lookahead reference waypoint.
            dx = ref[0] - px
            dy = ref[1] - py
            dist = jnp.maximum(jnp.hypot(dx, dy), 6.0)
            alpha = wrap_angle(jnp.arctan2(dy, dx) - yaw1)
            steer_des = jnp.arctan2(2.0 * model.tractor_wheelbase * jnp.sin(alpha), dist)
            u1 = jnp.clip(steer_des / model.steer_max, -1.0, 1.0)

            u = jnp.clip(jnp.stack([u0, u1]), -1.0, 1.0)
            return model.step_state(s, u), u

        _, controls = jax.lax.scan(body, state, refs)
        return controls  # (H, 2)

    controls_batch = jax.vmap(track_one)(waypoints_enu)  # (K, H, 2)
    return jnp.clip(fit_knots(controls_batch, basis), -1.0, 1.0)


def _lane_tracking_controls(
    state: jnp.ndarray,
    model: TruckModel,
    horizon: int,
    target_y: float,
    target_v: float,
) -> jnp.ndarray:
    """Kinematic tractor lane-tracking rollout to synthesize a smooth prior mode."""

    def body(s: jnp.ndarray, _):
        py, yaw1, v = s[1], s[2], s[3]
        a_des = jnp.clip(0.8 * (target_v - v), model.a_min, model.a_max)
        u0 = jnp.where(a_des >= 0.0, a_des / model.a_max, a_des / (-model.a_min))

        y_err = target_y - py
        desired_yaw = jnp.clip(0.11 * y_err, -0.32, 0.32)
        steer_des = jnp.clip(1.6 * (desired_yaw - yaw1), -model.steer_max, model.steer_max)
        u1 = steer_des / model.steer_max

        u = jnp.clip(jnp.stack([u0, u1]), -1.0, 1.0)
        return model.step_state(s, u), u

    _, controls = jax.lax.scan(body, state, None, length=horizon)
    return controls  # (H, 2)


@jax.jit
def mrm_brake_knots(
    state: jnp.ndarray,
    scenario: TruckScenario,
    basis: jnp.ndarray,
) -> jnp.ndarray:
    """Deterministic Minimum Risk Maneuver (MRM): hold lane & full braking."""
    horizon = basis.shape[0]
    pad = scenario.model.tractor_disc_radius + 0.3
    cur_y = jnp.clip(state[1], scenario.lane_y_min + pad, scenario.lane_y_max - pad)
    controls = _lane_tracking_controls(
        state, scenario.model, horizon, target_y=cur_y, target_v=0.0,
    )
    controls = controls.at[:, 0].set(-1.0)
    return jnp.clip(fit_knots(controls, basis), -1.0, 1.0)


@jax.jit
def generate_e2e_truck_priors(
    state: jnp.ndarray,
    scenario: TruckScenario,
    basis: jnp.ndarray,
    lane_width: float = 3.5,
) -> jnp.ndarray:
    """Synthesize 4 multimodal tractor-only E2E prior knot sequences, shape ``(4, 2*n_knots)``."""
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
    controls = jnp.stack(modes, axis=0)
    return jnp.clip(fit_knots(controls, basis), -1.0, 1.0)


# ---------------------------------------------------------------------------
# Post-processors: Raw E2E, MPPI, OT-MPC (SCD)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TruckPlannerConfig:
    """Configuration for L4 articulated-truck spline-space post-processors."""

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

    knots: jnp.ndarray
    step: jnp.ndarray


def _shift_knots(knots_flat: jnp.ndarray, basis: jnp.ndarray) -> jnp.ndarray:
    u = decode_knots(knots_flat, basis, control_dim=2)
    u_shifted = jnp.concatenate([u[:, 1:, :], u[:, -1:, :]], axis=1)
    return jnp.clip(fit_knots(u_shifted, basis), -1.0, 1.0)


class RawE2EPriorPlanner:
    """Baseline: executes the best unrefined tractor-only E2E prior directly."""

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

    def plan(self, key, state, scenario, ego, e2e_priors):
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

    def plan(self, key, state, scenario, ego, e2e_priors):
        return self._plan(key, state, scenario, ego, e2e_priors)

    def _plan_impl(self, key, state, scenario, ego, e2e_priors):
        cfg = self.config.scd
        m = cfg.n_proposals
        d = self.config.knot_dim

        shifted = _shift_knots(state.knots, self.basis)
        init_cands = jnp.concatenate([shifted, e2e_priors], axis=0)
        init_costs, _ = scenario.evaluate_knots(ego, init_cands, self.basis, e2e_priors)
        mean = init_cands[jnp.argmin(init_costs)]

        for _ in range(cfg.n_iterations):
            key, sub = jax.random.split(key)
            noise = jax.random.normal(sub, (m, d))
            proposals = mean[None, :] + cfg.sigma * noise
            costs, _ = scenario.evaluate_knots(ego, proposals, self.basis, e2e_priors)
            shifted_c = costs - jnp.min(costs)
            w = jax.nn.softmax(-cfg.beta * shifted_c)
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
    """Trailer-aware SCD OT-MPC (arXiv:2605.02147) post-processor for E2E priors."""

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

    def plan(self, key, state, scenario, ego, e2e_priors):
        return self._plan(key, state, scenario, ego, e2e_priors)

    def _plan_impl(self, key, state, scenario, ego, e2e_priors):
        cfg = self.config.scd
        n = cfg.n_particles

        mrm_knots = mrm_brake_knots(ego, scenario, self.basis)
        anchors = jnp.concatenate([e2e_priors, mrm_knots[None, :]], axis=0)

        shifted = _shift_knots(state.knots, self.basis)
        n_warm = max(0, min(n, int(round(self.config.warm_start_ratio * n))))
        n_fresh = n - n_warm

        fresh = anchors[jnp.arange(n_fresh) % anchors.shape[0]]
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
# Closed-loop articulated-truck evaluation
# ---------------------------------------------------------------------------


class TruckRolloutResult(NamedTuple):
    """Outcome of a closed-loop 49t articulated-truck simulation."""

    states: jnp.ndarray               # (T, 7)
    controls: jnp.ndarray             # (T, 2)
    gaps: jnp.ndarray                 # (T,)
    tractor_gaps: jnp.ndarray         # (T,)
    trailer_gaps: jnp.ndarray         # (T,)
    road_margins: jnp.ndarray         # (T,)
    lat_accels: jnp.ndarray           # (T,)
    hitch_angles_deg: jnp.ndarray     # (T,)
    times_ms: jnp.ndarray             # (T,)
    final_state: jnp.ndarray          # (7,)
    reached: bool
    collided: bool
    trailer_collided: bool
    road_violated: bool
    jackknifed: bool
    mrm_frames: int
    obstacle_positions: jnp.ndarray   # (T, K, 2)


def run_truck_closed_loop(
    planner,
    scenario: TruckScenario,
    key: jax.Array,
    max_frames: int = 120,
) -> TruckRolloutResult:
    """Run closed-loop 49t articulated-truck post-processing simulation."""
    import time

    cur_scen = scenario
    state = planner.reset(key, cur_scen)
    ego = cur_scen.initial_state
    basis = planner.basis

    states, controls, gaps, trc_gaps, trl_gaps = [], [], [], [], []
    road_margins, lat_accels, hitches, times, obs_hist = [], [], [], [], []
    reached = False
    collided = False
    trailer_collided = False
    road_violated = False
    jackknifed = False
    mrm_frames = 0

    for _ in range(max_frames):
        key, sub = jax.random.split(key)
        e2e_priors = generate_e2e_truck_priors(ego, cur_scen, basis)

        t0 = time.perf_counter()
        u0, state, info = planner.plan(sub, state, cur_scen, ego, e2e_priors)
        u0 = jax.block_until_ready(u0)
        times.append((time.perf_counter() - t0) * 1e3)

        u0 = jnp.clip(u0, -1.0, 1.0)
        t_gap, tr_gap = cur_scen.swept_tractor_trailer_gaps(ego, u0)
        gap = jnp.minimum(t_gap, tr_gap)
        rm = cur_scen.road_margin(ego)
        a_lat = jnp.abs(cur_scen.model.lateral_accel(ego[3], ego[5]))
        hitch_rad = jnp.abs(wrap_angle(ego[2] - ego[6]))

        states.append(ego)
        controls.append(u0)
        gaps.append(gap)
        trc_gaps.append(t_gap)
        trl_gaps.append(tr_gap)
        road_margins.append(rm)
        lat_accels.append(a_lat)
        hitches.append(jnp.rad2deg(hitch_rad))
        obs_hist.append(cur_scen.obstacles)
        if bool(info.get("mrm_triggered", False)):
            mrm_frames += 1

        if float(gap) < 0.0:
            collided = True
            if float(tr_gap) < 0.0:
                trailer_collided = True
            break
        if float(rm) < 0.0:
            road_violated = True
        if float(hitch_rad) > cur_scen.model.max_hitch_angle:
            jackknifed = True

        ego = cur_scen.model.step_state(ego, u0)
        cur_scen = cur_scen.advance_obstacles()
        if float(ego[0]) >= cur_scen.goal_x:
            reached = True
            break

    return TruckRolloutResult(
        states=jnp.stack(states),
        controls=jnp.stack(controls),
        gaps=jnp.stack(gaps),
        tractor_gaps=jnp.stack(trc_gaps),
        trailer_gaps=jnp.stack(trl_gaps),
        road_margins=jnp.stack(road_margins),
        lat_accels=jnp.stack(lat_accels),
        hitch_angles_deg=jnp.stack(hitches),
        times_ms=jnp.asarray(times),
        final_state=ego,
        reached=reached,
        collided=collided,
        trailer_collided=trailer_collided,
        road_violated=road_violated,
        jackknifed=jackknifed,
        mrm_frames=mrm_frames,
        obstacle_positions=jnp.stack(obs_hist),
    )


# ---------------------------------------------------------------------------
# L4 49t Articulated Truck benchmark scenarios
# ---------------------------------------------------------------------------


def slow_lead_overtake_scenario() -> TruckScenario:
    """3-lane (3.75m) highway: slow 12m truck ahead + right-lane car; left overtake open."""
    return TruckScenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 11.0, 0.0, 0.0, 0.0]),
        goal_x=95.0,
        target_lane_y=0.0,
        cruise_speed=12.5,
        lane_y_min=-5.625,
        lane_y_max=5.625,
        obstacles=jnp.array([
            [28.0, 0.0],     # slow 12m lead truck in ego lane
            [32.0, -3.75],   # right-lane passenger car blocking right pass
            [78.0, 3.75],    # distant left-lane car requiring timely return
        ]),
        obstacle_radii=jnp.zeros((3,), dtype=jnp.float32),
        obstacle_velocities=jnp.array([
            [4.5, 0.0],
            [7.0, 0.0],
            [6.5, 0.0],
        ]),
        obstacle_yaws=jnp.array([0.0, 0.0, 0.0]),
        obstacle_sizes=jnp.array([
            [11.0, 2.55],
            [4.8, 2.0],
            [4.8, 2.0],
        ]),
        safe_margin=0.5,
        speed_weight=1.5,
    )


def cut_in_avoidance_scenario() -> TruckScenario:
    """Adjacent passenger car cuts aggressively into ego lane; 49t brake lag + OBB tested."""
    return TruckScenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 11.5, 0.0, 0.0, 0.0]),
        goal_x=95.0,
        target_lane_y=0.0,
        cruise_speed=12.0,
        lane_y_min=-5.625,
        lane_y_max=5.625,
        obstacles=jnp.array([
            [24.0, 3.75],    # aggressive cut-in car from left lane
            [56.0, -0.1],    # slower downstream truck in center lane
            [60.0, 3.75],    # left-lane car alongside downstream truck
        ]),
        obstacle_radii=jnp.zeros((3,), dtype=jnp.float32),
        obstacle_velocities=jnp.array([
            [6.0, -1.05],
            [5.5, 0.0],
            [6.5, 0.0],
        ]),
        obstacle_yaws=jnp.array([-0.15, 0.0, 0.0]),
        obstacle_sizes=jnp.array([
            [4.8, 2.0],
            [9.0, 2.5],
            [4.8, 2.0],
        ]),
        safe_margin=0.5,
        speed_weight=1.2,
    )


def tight_workzone_scenario() -> TruckScenario:
    """Stalled box-truck + workzone barriers testing 13m trailer inner-wheel off-tracking."""
    return TruckScenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]),
        goal_x=95.0,
        target_lane_y=0.0,
        cruise_speed=10.5,
        lane_y_min=-5.625,
        lane_y_max=5.625,
        obstacles=jnp.array([
            [26.0, 0.0],     # stalled box truck dead center
            [48.0, 3.9],     # left workzone barrier
            [48.0, -3.9],    # right workzone barrier
            [72.0, -0.2],    # moving service truck ahead
        ]),
        obstacle_radii=jnp.zeros((4,), dtype=jnp.float32),
        obstacle_velocities=jnp.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [4.0, 0.0],
        ]),
        obstacle_yaws=jnp.array([0.0, 0.0, 0.0, 0.0]),
        obstacle_sizes=jnp.array([
            [6.5, 2.4],
            [4.0, 1.2],
            [4.0, 1.2],
            [7.0, 2.4],
        ]),
        safe_margin=0.5,
        speed_weight=1.2,
    )


def trailer_swept_chicane_scenario() -> TruckScenario:
    """Tight alternating highway chicane where tractor-only E2E clips the 13m trailer."""
    return TruckScenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]),
        goal_x=95.0,
        target_lane_y=0.0,
        cruise_speed=10.5,
        lane_y_min=-5.625,
        lane_y_max=5.625,
        obstacles=jnp.array([
            [26.0, -1.6],    # right-side workzone truck forcing left swing
            [46.0, 1.8],     # left-side barrier forcing right return (trailer sweep trap!)
            [68.0, -1.6],    # second right-side hazard
        ]),
        obstacle_radii=jnp.zeros((3,), dtype=jnp.float32),
        obstacle_velocities=jnp.zeros((3, 2), dtype=jnp.float32),
        obstacle_yaws=jnp.array([0.0, 0.0, 0.0]),
        obstacle_sizes=jnp.array([
            [7.5, 2.5],
            [6.0, 2.2],
            [7.5, 2.5],
        ]),
        safe_margin=0.5,
        speed_weight=1.2,
    )


TRUCK_SCENARIOS: dict[str, Callable[[], TruckScenario]] = {
    "overtake": slow_lead_overtake_scenario,
    "cut_in": cut_in_avoidance_scenario,
    "workzone": tight_workzone_scenario,
    "chicane": trailer_swept_chicane_scenario,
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
    "waypoints_to_knots",
    "wrap_angle",
]

"""PyTorch CUDA GPU implementation of L4 Articulated Truck OT-MPC (SCD) & MPPI.

Exact numerical mirror of ``etd.planning.truck`` and ``etd.planning.scd``
(Pacelli, Ratheesh & Theodorou, 2026, arXiv:2605.02147 Algorithm 2), designed
to run the entire proposal rollout, 8-disc OBB collision check, curved 2D map
SDF lookup, and log-domain Sinkhorn update natively on GPU with zero CPU-GPU
sync inside the optimization loop.

Also serves as the 1-to-1 architectural blueprint for the upcoming C++17 + CUDA
deployment downstream of FlowDrive GuardModel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class TruckParamsTorch:
    """Exact real ``robotruck`` parameters from ``vehicle_param.yaml``."""

    dt: float = 0.1
    tractor_wheelbase: float = 4.475
    tractor_length: float = 7.5
    tractor_width: float = 3.056
    tractor_rear_overhang: float = 1.504
    hitch_offset: float = -0.326
    trailer_length: float = 13.0
    trailer_width: float = 2.55
    trailer_wheelbase: float = 8.095
    trailer_rear_overhang: float = 3.55
    v_min: float = 0.0
    v_max: float = 15.0
    a_min: float = -4.0
    a_max: float = 1.5
    steer_max: float = 0.712
    tau_accel: float = 0.35
    tau_steer: float = 0.27
    max_hitch_angle: float = math.radians(65.0)
    a_lat_max: float = 2.5

    @property
    def tractor_disc_radius(self) -> float:
        return 0.5 * self.tractor_width

    @property
    def trailer_disc_radius(self) -> float:
        return 0.5 * self.trailer_width

    @property
    def tractor_disc_x(self) -> tuple[float, float, float]:
        r = self.tractor_disc_radius
        rear = -self.tractor_rear_overhang + r
        front = (self.tractor_length - self.tractor_rear_overhang) - r
        return (rear, 0.5 * (rear + front), front)

    @property
    def trailer_disc_s(self) -> tuple[float, float, float, float, float]:
        r = self.trailer_disc_radius
        tail_from_hitch = self.trailer_wheelbase + self.trailer_rear_overhang
        front_from_hitch = tail_from_hitch - self.trailer_length
        s_front = front_from_hitch + r
        s_tail = tail_from_hitch - r
        return tuple(
            s_front + (s_tail - s_front) * (i / 4.0) for i in range(5)
        )  # type: ignore[return-value]


@dataclass(frozen=True)
class SCDConfigTorch:
    """Hyperparameters for GPU Sinkhorn Coordinate Descent (Algorithm 2)."""

    n_particles: int = 12
    n_proposals: int = 128
    n_iterations: int = 4
    beta: float = 0.15
    epsilon: float = 0.05
    eta: float = 0.5
    sigma: float = 0.25
    global_ratio: float = 0.2
    global_sigma: float = 0.45
    sinkhorn_iterations: int = 30
    horizon: int = 40
    n_knots: int = 8


@dataclass(frozen=True)
class CostWeightsTorch:
    """Cost weights matching ``TruckScenario`` defaults."""

    safe_margin: float = 0.5
    collision_weight: float = 8000.0
    margin_weight: float = 250.0
    road_weight: float = 4000.0
    hitch_weight: float = 3000.0
    lat_accel_weight: float = 120.0
    lane_weight: float = 0.6
    speed_weight: float = 0.8
    yaw_weight: float = 15.0
    comfort_weight: float = 2.0
    prior_weight: float = 1.0
    box_weight: float = 200.0


def wrap_angle_torch(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def make_bspline_basis_torch(
    horizon: int,
    n_knots: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build clamped uniform cubic B-spline basis ``(H, n_knots)`` and its pinv ``(n_knots, H)``."""
    if n_knots == 1:
        b = torch.ones((horizon, 1), dtype=torch.float32, device=device)
        return b, torch.linalg.pinv(b)

    degree = min(3, n_knots - 1)
    n_internal = n_knots - degree - 1
    internal = (
        np.linspace(0.0, 1.0, n_internal + 2, dtype=np.float32)[1:-1]
        if n_internal > 0
        else np.zeros((0,), dtype=np.float32)
    )
    knots = np.concatenate([
        np.zeros(degree + 1, dtype=np.float32),
        internal,
        np.ones(degree + 1, dtype=np.float32),
    ])
    t = np.linspace(0.0, 1.0, horizon, dtype=np.float32)
    t_eval = np.where(t >= 1.0, 1.0 - 1e-6, t)
    n_spans = len(knots) - 1
    basis = np.stack(
        [
            np.where((t_eval >= knots[i]) & (t_eval < knots[i + 1]), 1.0, 0.0)
            for i in range(n_spans)
        ],
        axis=1,
    )
    for deg in range(1, degree + 1):
        cols = []
        for i in range(n_spans - deg):
            d1 = knots[i + deg] - knots[i]
            d2 = knots[i + deg + 1] - knots[i + 1]
            left = ((t_eval - knots[i]) / d1) * basis[:, i] if d1 > 0.0 else np.zeros_like(t_eval)
            right = (
                ((knots[i + deg + 1] - t_eval) / d2) * basis[:, i + 1]
                if d2 > 0.0
                else np.zeros_like(t_eval)
            )
            cols.append(left + right)
        basis = np.stack(cols, axis=1)
    basis = basis / np.maximum(np.sum(basis, axis=1, keepdims=True), 1e-8)
    b_t = torch.as_tensor(basis, dtype=torch.float32, device=device)
    pinv_t = torch.linalg.pinv(b_t)
    return b_t, pinv_t


class TruckGPUSolver:
    """Batched PyTorch CUDA solver for articulated truck OT-MPC (SCD) and MPPI."""

    def __init__(
        self,
        params: TruckParamsTorch = TruckParamsTorch(),
        cfg: SCDConfigTorch = SCDConfigTorch(),
        weights: CostWeightsTorch = CostWeightsTorch(),
        device: str | torch.device = "cuda",
        use_triton: bool = False,
    ) -> None:
        self.params = params
        self.cfg = cfg
        self.weights = weights
        self.device = torch.device(device)
        self.use_triton = use_triton

        self.basis, self.basis_pinv = make_bspline_basis_torch(
            cfg.horizon, cfg.n_knots, self.device,
        )
        self.basis_pinv_np = self.basis_pinv.cpu().numpy()
        self.trc_x = torch.tensor(params.tractor_disc_x, dtype=torch.float32, device=self.device)
        self.trl_s = torch.tensor(params.trailer_disc_s, dtype=torch.float32, device=self.device)
        self.disc_radii = torch.tensor(
            [params.tractor_disc_radius] * 3 + [params.trailer_disc_radius] * 5,
            dtype=torch.float32,
            device=self.device,
        )
        self.t_horizon = (
            torch.arange(1, cfg.horizon + 1, dtype=torch.float32, device=self.device) * params.dt
        )
        self.t_guard = torch.arange(1, 9, dtype=torch.float32, device=self.device) * 0.5

        # Precompute Ego-Local 2D SDF grid coordinates on GPU (160 x 96 @ 0.5 m)
        self.sdf_x_min = -24.0
        self.sdf_y_min = -24.0
        self.sdf_res = 0.5
        gx = torch.arange(-24.0, 56.0, 0.5, dtype=torch.float32, device=self.device) + 0.25
        gy = torch.arange(-24.0, 24.0, 0.5, dtype=torch.float32, device=self.device) + 0.25
        self.grid_x, self.grid_y = torch.meshgrid(gx, gy, indexing="ij")  # (160, 96)

    def compile_kernels(self, mode: str = "default") -> None:
        """Fuse Python loop kernel launches into Triton GPU kernels via ``torch.compile``."""
        for attr in (
            "rollout_batch",
            "evaluate_knots",
            "sinkhorn_log_domain",
            "waypoints_to_knots",
            "make_rule_priors",
        ):
            setattr(self, attr, torch.compile(getattr(self, attr), mode=mode))

    def decode_knots(self, knots_flat: torch.Tensor) -> torch.Tensor:
        """``(..., 2*K)`` -> ``(..., H, 2)``."""
        leading = knots_flat.shape[:-1]
        knots = knots_flat.reshape(*leading, self.cfg.n_knots, 2)
        return torch.einsum("hk,...kc->...hc", self.basis, knots)

    def fit_knots(self, controls: torch.Tensor) -> torch.Tensor:
        """``(..., H, 2)`` -> ``(..., 2*K)``."""
        knots = torch.einsum("kh,...hc->...kc", self.basis_pinv, controls)
        return knots.reshape(*controls.shape[:-2], -1)

    @torch.no_grad()
    def build_corridor_sdf_gpu(
        self,
        centerlines: torch.Tensor,  # (L, P, 2) on GPU, NaN-padded
        lane_half_width: float = 3.25,
    ) -> torch.Tensor | None:
        """Compute exact Ego-Local 2D curved corridor SDF directly on GPU."""
        # Gather valid segments across all lanes
        p0 = centerlines[:, :-1, :]  # (L, P-1, 2)
        p1 = centerlines[:, 1:, :]   # (L, P-1, 2)
        valid = torch.isfinite(p0).all(dim=-1) & torch.isfinite(p1).all(dim=-1)
        if not bool(valid.any()):
            return None
        a = p0[valid]  # (S, 2)
        b = p1[valid]  # (S, 2)
        ab = b - a     # (S, 2)
        ab2 = torch.clamp((ab * ab).sum(dim=-1), min=1e-6)  # (S,)

        px = self.grid_x[:, :, None] - a[None, None, :, 0]
        py = self.grid_y[:, :, None] - a[None, None, :, 1]
        proj = px * ab[None, None, :, 0] + py * ab[None, None, :, 1]
        t = torch.clamp(proj / ab2[None, None, :], 0.0, 1.0)
        dx = px - t * ab[None, None, :, 0]
        dy = py - t * ab[None, None, :, 1]
        min_d = torch.sqrt(torch.min(dx * dx + dy * dy, dim=-1).values)
        return lane_half_width - min_d  # (160, 96)

    @torch.no_grad()
    def step_state_batch(
        self,
        state: torch.Tensor,   # (..., 7)
        u_norm: torch.Tensor,  # (..., 2)
    ) -> torch.Tensor:
        """Single-step batched 7D articulated tractor-trailer RK4 dynamics."""
        p = self.params
        px = state[..., 0]
        py = state[..., 1]
        yaw1 = state[..., 2]
        v = state[..., 3]
        a = state[..., 4]
        steer = state[..., 5]
        yaw2 = state[..., 6]

        u_a = torch.clamp(u_norm[..., 0], -1.0, 1.0)
        u_s = torch.clamp(u_norm[..., 1], -1.0, 1.0)
        a_cmd = torch.where(u_a >= 0.0, u_a * p.a_max, u_a * (-p.a_min))
        steer_cmd = u_s * p.steer_max

        alpha_a = min(1.0, p.dt / max(p.tau_accel, 1e-4))
        alpha_s = min(1.0, p.dt / max(p.tau_steer, 1e-4))
        a_next = torch.clamp(a + alpha_a * (a_cmd - a), p.a_min, p.a_max)
        steer_next = torch.clamp(steer + alpha_s * (steer_cmd - steer), -p.steer_max, p.steer_max)

        v_next = torch.clamp(v + p.dt * a_next, p.v_min, p.v_max)
        v_mid = 0.5 * (v + v_next)
        yaw_mid = yaw1 + 0.5 * p.dt * v_mid / p.tractor_wheelbase * torch.tan(steer_next)

        px_next = px + p.dt * v_mid * torch.cos(yaw_mid)
        py_next = py + p.dt * v_mid * torch.sin(yaw_mid)
        yaw1_next = wrap_angle_torch(
            yaw1 + p.dt * v_next / p.tractor_wheelbase * torch.tan(steer_next)
        )

        # RK4 trailer heading ODE
        dth1 = wrap_angle_torch(yaw1_next - yaw1)
        w1 = dth1 / p.dt
        inv_l2 = 1.0 / p.trailer_wheelbase
        h_ratio = p.hitch_offset * inv_l2

        def deriv(tau: float, th2: torch.Tensor) -> torch.Tensor:
            h = (yaw1 + tau * dth1) - th2
            return (v_mid * inv_l2) * torch.sin(h) - h_ratio * w1 * torch.cos(h)

        k1 = deriv(0.0, yaw2)
        k2 = deriv(0.5, yaw2 + 0.5 * p.dt * k1)
        k3 = deriv(0.5, yaw2 + 0.5 * p.dt * k2)
        k4 = deriv(1.0, yaw2 + p.dt * k3)
        yaw2_next = wrap_angle_torch(yaw2 + (p.dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

        return torch.stack([px_next, py_next, yaw1_next, v_next, a_next, steer_next, yaw2_next], -1)

    @torch.no_grad()
    def rollout_batch(
        self,
        start: torch.Tensor,   # (7,)
        u_clip: torch.Tensor,  # (M, H, 2)
    ) -> torch.Tensor:         # (M, H, 7)
        m, h, _ = u_clip.shape
        s = start.unsqueeze(0).expand(m, 7).clone()
        traj = torch.empty((m, h, 7), dtype=torch.float32, device=self.device)
        for t in range(h):
            s = self.step_state_batch(s, u_clip[:, t, :])
            traj[:, t, :] = s
        return traj

    @torch.no_grad()
    def footprint_centers(
        self,
        pos: torch.Tensor,   # (..., 2)
        yaw1: torch.Tensor,  # (...)
        yaw2: torch.Tensor,  # (...)
    ) -> torch.Tensor:       # (..., 8, 2)
        c1, s1 = torch.cos(yaw1), torch.sin(yaw1)
        c2, s2 = torch.cos(yaw2), torch.sin(yaw2)
        d1 = torch.stack([c1, s1], dim=-1)  # (..., 2)
        d2 = torch.stack([c2, s2], dim=-1)  # (..., 2)
        lead = [1] * (pos.ndim - 1)
        trc = pos.unsqueeze(-2) + self.trc_x.view(*lead, 3, 1) * d1.unsqueeze(-2)
        hitch = pos - self.params.hitch_offset * d1
        trl = hitch.unsqueeze(-2) - self.trl_s.view(*lead, 5, 1) * d2.unsqueeze(-2)
        return torch.cat([trc, trl], dim=-2)

    @torch.no_grad()
    def sample_map_sdf(self, sdf_grid: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        nx, ny = sdf_grid.shape
        gx = torch.clamp((xy[..., 0] - self.sdf_x_min) / self.sdf_res, 0.0, nx - 1.001)
        gy = torch.clamp((xy[..., 1] - self.sdf_y_min) / self.sdf_res, 0.0, ny - 1.001)
        ix0 = gx.long()
        iy0 = gy.long()
        ix1 = torch.clamp(ix0 + 1, max=nx - 1)
        iy1 = torch.clamp(iy0 + 1, max=ny - 1)
        fx = gx - ix0.float()
        fy = gy - iy0.float()
        v00 = sdf_grid[ix0, iy0]
        v10 = sdf_grid[ix1, iy0]
        v01 = sdf_grid[ix0, iy1]
        v11 = sdf_grid[ix1, iy1]
        return (
            (1.0 - fx) * (1.0 - fy) * v00
            + fx * (1.0 - fy) * v10
            + (1.0 - fx) * fy * v01
            + fx * fy * v11
        )

    @torch.no_grad()
    def evaluate_knots(
        self,
        start: torch.Tensor,                # (7,)
        knots_flat: torch.Tensor,           # (M, 2*K)
        obs_pos: torch.Tensor,              # (K_obs, 2)
        obs_vel: torch.Tensor,              # (K_obs, 2)
        obs_yaw: torch.Tensor,              # (K_obs,)
        obs_size: torch.Tensor,             # (K_obs, 2)
        cruise_speed: float,
        lane_y_min: float,
        lane_y_max: float,
        map_sdf: torch.Tensor | None,
        e2e_priors: torch.Tensor | None,    # (P, 2*K)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_triton and knots_flat.is_cuda:
            from etd.planning.truck_triton_kernel import evaluate_knots_triton

            obs_7 = torch.cat(
                [obs_pos, obs_vel, obs_yaw.unsqueeze(-1), obs_size], dim=-1,
            ).contiguous()
            return evaluate_knots_triton(
                start, knots_flat, self.basis, obs_7,
                cruise_speed, lane_y_min, lane_y_max, map_sdf, e2e_priors,
                self.params, self.weights,
                self.sdf_x_min, self.sdf_y_min, self.sdf_res,
            )
        w = self.weights
        p = self.params
        u_seq = self.decode_knots(knots_flat)  # (M, H, 2)
        u_clip = torch.clamp(u_seq, -1.0, 1.0)
        traj = self.rollout_batch(start, u_clip)  # (M, H, 7)

        pos = traj[..., :2]
        yaw1 = traj[..., 2]
        vel = traj[..., 3]
        acc = traj[..., 4]
        steer = traj[..., 5]
        yaw2 = traj[..., 6]

        discs = self.footprint_centers(pos, yaw1, yaw2)  # (M, H, 8, 2)

        # 1. Exact vectorized 8-disc vs K_obs OBB SDF
        obs_traj = (
            obs_pos.unsqueeze(0)
            + self.t_horizon[:, None, None] * obs_vel.unsqueeze(0)
        )  # (H, K_obs, 2)
        diff = discs.unsqueeze(3) - obs_traj[None, :, None, :, :]  # (M, H, 8, K_obs, 2)
        c_o = torch.cos(obs_yaw)[None, None, None, :]
        s_o = torch.sin(obs_yaw)[None, None, None, :]
        lx = diff[..., 0] * c_o + diff[..., 1] * s_o
        ly = -diff[..., 0] * s_o + diff[..., 1] * c_o
        qx = torch.abs(lx) - 0.5 * obs_size[None, None, None, :, 0]
        qy = torch.abs(ly) - 0.5 * obs_size[None, None, None, :, 1]
        outside = torch.hypot(torch.clamp(qx, min=0.0), torch.clamp(qy, min=0.0))
        inside = torch.clamp(torch.maximum(qx, qy), max=0.0)
        gaps = (outside + inside) - self.disc_radii[None, None, :, None]

        min_obs_gap = gaps.amin(dim=(1, 2, 3))
        pen = torch.clamp(-gaps, min=0.0)
        intr = torch.clamp(w.safe_margin - gaps, min=0.0)
        coll_cost = (
            (pen > 0.0).float().sum(dim=(1, 2, 3)) * w.collision_weight
            + (pen * pen).sum(dim=(1, 2, 3)) * w.collision_weight
        )
        margin_cost = (intr * intr).sum(dim=(1, 2, 3)) * w.margin_weight

        # 2. 8-disc curved 2D Map SDF (or straight corridor fallback)
        if map_sdf is not None:
            sdf_discs = self.sample_map_sdf(map_sdf, discs) - self.disc_radii[None, None, :]
            road_viol = torch.clamp(-sdf_discs, min=0.0)
            min_road_margin = sdf_discs.amin(dim=(1, 2))
        else:
            y_d = discs[..., 1]
            r_b = self.disc_radii[None, None, :]
            viol_lo = torch.clamp(lane_y_min - (y_d - r_b), min=0.0)
            viol_hi = torch.clamp((y_d + r_b) - lane_y_max, min=0.0)
            road_viol = viol_lo + viol_hi
            min_road_margin = torch.minimum(
                y_d - r_b - lane_y_min, lane_y_max - (y_d + r_b),
            ).amin(dim=(1, 2))
        road_cost = (
            (road_viol > 0.0).float().sum(dim=(1, 2)) * w.road_weight
            + (road_viol * road_viol).sum(dim=(1, 2)) * w.road_weight
        )

        # 3. Jackknife hitch-angle limit
        hitch_abs = torch.abs(wrap_angle_torch(yaw1 - yaw2))
        max_hitch = hitch_abs.amax(dim=1)
        hitch_ex = torch.clamp(hitch_abs - p.max_hitch_angle, min=0.0)
        hitch_cost = (
            (hitch_ex > 0.0).float().sum(dim=1) * w.hitch_weight
            + (hitch_ex * hitch_ex).sum(dim=1) * w.hitch_weight
        )

        # 4. Lateral accel limit
        a_lat = torch.abs((vel * vel) / p.tractor_wheelbase * torch.tan(steer))
        lat_ex = torch.clamp(a_lat - p.a_lat_max, min=0.0)
        lat_cost = (lat_ex * lat_ex).sum(dim=1) * w.lat_accel_weight

        # 5. Speed, lane, yaw, comfort
        speed_cost = ((vel - cruise_speed) ** 2).sum(dim=1) * w.speed_weight
        lane_cost = (pos[..., 1] ** 2).sum(dim=1) * w.lane_weight
        yaw_cost = ((yaw1 * yaw1).sum(dim=1) + 0.5 * (yaw2 * yaw2).sum(dim=1)) * w.yaw_weight
        jerk = torch.diff(acc, dim=1) / p.dt
        steer_rate = torch.diff(steer, dim=1) / p.dt
        comfort_cost = (
            (jerk * jerk).sum(dim=1) * 0.25
            + (steer_rate * steer_rate).sum(dim=1) * 4.0
            + (u_clip * u_clip).sum(dim=(1, 2)) * 0.1
        ) * w.comfort_weight

        # 6. Box & E2E prior anchor
        exceed = torch.clamp(torch.abs(knots_flat) - 1.0, min=0.0)
        box_cost = (exceed * exceed).sum(dim=1) * w.box_weight
        if e2e_priors is not None and e2e_priors.shape[0] > 0:
            dp = knots_flat[:, None, :] - e2e_priors[None, :, :]
            prior_cost = (dp * dp).sum(dim=-1).amin(dim=1) * w.prior_weight
        else:
            prior_cost = torch.zeros_like(box_cost)

        total_cost = (
            coll_cost + margin_cost + road_cost + hitch_cost + lat_cost
            + speed_cost + lane_cost + yaw_cost + comfort_cost + box_cost + prior_cost
        )
        is_safe = (
            (min_obs_gap >= 0.0)
            & (min_road_margin >= 0.0)
            & (max_hitch <= p.max_hitch_angle)
        )
        return total_cost, is_safe

    def _step_state_cpu(
        self, s: np.ndarray, u0: float, u1: float,
    ) -> np.ndarray:
        p = self.params
        px, py, yaw1, v, a, steer, yaw2 = (
            float(s[0]), float(s[1]), float(s[2]), float(s[3]),
            float(s[4]), float(s[5]), float(s[6]),
        )
        u0 = max(-1.0, min(1.0, u0))
        u1 = max(-1.0, min(1.0, u1))
        a_cmd = u0 * p.a_max if u0 >= 0.0 else u0 * (-p.a_min)
        steer_cmd = u1 * p.steer_max
        aa = min(1.0, p.dt / max(p.tau_accel, 1e-4))
        as_ = min(1.0, p.dt / max(p.tau_steer, 1e-4))
        a_n = max(p.a_min, min(p.a_max, a + aa * (a_cmd - a)))
        st_n = max(-p.steer_max, min(p.steer_max, steer + as_ * (steer_cmd - steer)))
        v_n = max(p.v_min, min(p.v_max, v + p.dt * a_n))
        vm = 0.5 * (v + v_n)
        tan_s = math.tan(st_n)
        ym = yaw1 + 0.5 * p.dt * vm / p.tractor_wheelbase * tan_s
        px_n = px + p.dt * vm * math.cos(ym)
        py_n = py + p.dt * vm * math.sin(ym)
        raw_y1 = yaw1 + p.dt * v_n / p.tractor_wheelbase * tan_s
        y1_n = (raw_y1 + math.pi) % (2.0 * math.pi) - math.pi
        return np.array([px_n, py_n, y1_n, v_n, a_n, st_n, yaw2], dtype=np.float32)

    @torch.no_grad()
    def make_priors_hybrid_cpu_to_gpu(
        self,
        start_np: np.ndarray,   # (7,)
        g_pts_np: np.ndarray,   # (8, 4)
        cruise_speed: float,
        lane_y_min: float,
        lane_y_max: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute GuardModel + 5 rule priors on CPU (<0.2 ms) and upload once to GPU."""
        p = self.params
        h = self.cfg.horizon
        t_h = (np.arange(1, h + 1, dtype=np.float32)) * p.dt
        t_src = np.concatenate([[0.0], np.arange(1, 9, dtype=np.float32) * 0.5])
        ref_x = np.interp(t_h + 0.8, t_src, np.concatenate([[start_np[0]], g_pts_np[:, 0]]))
        ref_y = np.interp(t_h + 0.8, t_src, np.concatenate([[start_np[1]], g_pts_np[:, 1]]))
        ref_v = np.interp(t_h, t_src, np.concatenate([[start_np[3]], g_pts_np[:, 3]]))

        ctrls = np.empty((6, h, 2), dtype=np.float32)
        # Mode 0: GuardModel pure-pursuit tracker
        s = start_np.copy()
        for t in range(h):
            a_des = max(p.a_min, min(p.a_max, 0.9 * (float(ref_v[t]) - float(s[3]))))
            u0 = a_des / p.a_max if a_des >= 0.0 else a_des / (-p.a_min)
            dx, dy = float(ref_x[t]) - float(s[0]), float(ref_y[t]) - float(s[1])
            dist = max(math.hypot(dx, dy), 6.0)
            alpha = ((math.atan2(dy, dx) - float(s[2])) + math.pi) % (2.0 * math.pi) - math.pi
            st_des = math.atan2(2.0 * p.tractor_wheelbase * math.sin(alpha), dist)
            u1 = max(-1.0, min(1.0, st_des / p.steer_max))
            ctrls[0, t] = (max(-1.0, min(1.0, u0)), u1)
            s = self._step_state_cpu(s, ctrls[0, t, 0], ctrls[0, t, 1])

        # Modes 1..5: rule-based priors (cruise, slow, left, right, MRM brake)
        pad = p.tractor_disc_radius + 0.3
        cur_y = max(lane_y_min + pad, min(lane_y_max - pad, float(start_np[1])))
        targets = [
            (cur_y, cruise_speed),
            (cur_y, 0.5 * cruise_speed),
            (min(cur_y + 3.5, lane_y_max - pad), 0.9 * cruise_speed),
            (max(cur_y - 3.5, lane_y_min + pad), 0.9 * cruise_speed),
            (cur_y, 0.0),
        ]
        for mi, (ty, tv) in enumerate(targets, start=1):
            s = start_np.copy()
            for t in range(h):
                a_des = max(p.a_min, min(p.a_max, 0.8 * (tv - float(s[3]))))
                u0 = -1.0 if mi == 5 else (a_des / p.a_max if a_des >= 0.0 else a_des / (-p.a_min))
                dyaw = max(-0.32, min(0.32, 0.11 * (ty - float(s[1]))))
                st_des = max(-p.steer_max, min(p.steer_max, 1.6 * (dyaw - float(s[2]))))
                u1 = st_des / p.steer_max
                ctrls[mi, t] = (max(-1.0, min(1.0, u0)), max(-1.0, min(1.0, u1)))
                s = self._step_state_cpu(s, ctrls[mi, t, 0], ctrls[mi, t, 1])

        knots_np = np.clip(
            np.einsum("kh,mhc->mkc", self.basis_pinv_np, ctrls).reshape(6, -1), -1.0, 1.0,
        ).astype(np.float32)
        knots_gpu = torch.as_tensor(knots_np, device=self.device)
        return knots_gpu[0:1], knots_gpu, knots_gpu[5]

    @torch.no_grad()
    def waypoints_to_knots(
        self,
        start: torch.Tensor,    # (7,)
        g_pts: torch.Tensor,    # (8, 4)
    ) -> torch.Tensor:          # (1, 2*K)
        """Pure-pursuit conversion of GuardModel 8x0.5s waypoints into B-spline knots."""
        p = self.params
        t_src = torch.cat([torch.zeros(1, device=self.device), self.t_guard])
        x_src = torch.cat([start[0:1], g_pts[:, 0]])
        y_src = torch.cat([start[1:2], g_pts[:, 1]])
        v_src = torch.cat([start[3:4], g_pts[:, 3]])

        def _interp1d(tq: torch.Tensor, ts: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
            tq_c = torch.clamp(tq, ts[0], ts[-1])
            idx = torch.clamp(torch.searchsorted(ts, tq_c, right=True) - 1, 0, len(ts) - 2)
            frac = (tq_c - ts[idx]) / torch.clamp(ts[idx + 1] - ts[idx], min=1e-6)
            return ys[idx] + frac * (ys[idx + 1] - ys[idx])

        ref_x = _interp1d(self.t_horizon + 0.8, t_src, x_src)
        ref_y = _interp1d(self.t_horizon + 0.8, t_src, y_src)
        ref_v = _interp1d(self.t_horizon, t_src, v_src)

        s = start.clone()
        controls = torch.empty((self.cfg.horizon, 2), dtype=torch.float32, device=self.device)
        for t in range(self.cfg.horizon):
            a_des = torch.clamp(0.9 * (ref_v[t] - s[3]), p.a_min, p.a_max)
            u0 = torch.where(a_des >= 0.0, a_des / p.a_max, a_des / (-p.a_min))
            dx = ref_x[t] - s[0]
            dy = ref_y[t] - s[1]
            dist = torch.clamp(torch.hypot(dx, dy), min=6.0)
            alpha = wrap_angle_torch(torch.atan2(dy, dx) - s[2])
            steer_des = torch.atan2(2.0 * p.tractor_wheelbase * torch.sin(alpha), dist)
            u1 = torch.clamp(steer_des / p.steer_max, -1.0, 1.0)
            u = torch.clamp(torch.stack([u0, u1]), -1.0, 1.0)
            controls[t] = u
            s = self.step_state_batch(s, u)
        return torch.clamp(self.fit_knots(controls.unsqueeze(0)), -1.0, 1.0)

    @torch.no_grad()
    def make_rule_priors(
        self,
        start: torch.Tensor,
        cruise_speed: float,
        lane_y_min: float,
        lane_y_max: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate 5 rule-based multimodal priors + deterministic MRM brake knots on GPU."""
        p = self.params
        pad = p.tractor_disc_radius + 0.3
        cur_y = float(torch.clamp(start[1], lane_y_min + pad, lane_y_max - pad))
        targets_y = torch.tensor(
            [cur_y, cur_y, min(cur_y + 3.5, lane_y_max - pad),
             max(cur_y - 3.5, lane_y_min + pad), cur_y],
            dtype=torch.float32,
            device=self.device,
        )
        targets_v = torch.tensor(
            [cruise_speed, 0.5 * cruise_speed, 0.9 * cruise_speed, 0.9 * cruise_speed, 0.0],
            dtype=torch.float32,
            device=self.device,
        )
        s = start.unsqueeze(0).expand(5, 7).clone()
        ctrls = torch.empty((5, self.cfg.horizon, 2), dtype=torch.float32, device=self.device)
        for t in range(self.cfg.horizon):
            a_des = torch.clamp(0.8 * (targets_v - s[:, 3]), p.a_min, p.a_max)
            u0 = torch.where(a_des >= 0.0, a_des / p.a_max, a_des / (-p.a_min))
            desired_yaw = torch.clamp(0.11 * (targets_y - s[:, 1]), -0.32, 0.32)
            steer_des = torch.clamp(1.6 * (desired_yaw - s[:, 2]), -p.steer_max, p.steer_max)
            u = torch.clamp(torch.stack([u0, steer_des / p.steer_max], dim=-1), -1.0, 1.0)
            ctrls[:, t, :] = u
            s = self.step_state_batch(s, u)
        ctrls[4, :, 0] = -1.0  # full brake on MRM mode
        knots = torch.clamp(self.fit_knots(ctrls), -1.0, 1.0)
        return knots, knots[4]

    @torch.no_grad()
    def sinkhorn_log_domain(
        self,
        cost_c: torch.Tensor,   # (N, M)
        log_q: torch.Tensor,    # (N,)
        log_p: torch.Tensor,    # (M,)
    ) -> torch.Tensor:          # (N, M) transport plan
        eps = self.cfg.epsilon
        med = torch.clamp(torch.median(cost_c), min=1e-6)
        c_norm = cost_c / med
        neg_c_eps = -c_norm / eps
        f = torch.zeros_like(log_q)
        g = torch.zeros_like(log_p)
        for _ in range(self.cfg.sinkhorn_iterations):
            f = log_q - torch.logsumexp(neg_c_eps + g.unsqueeze(0), dim=1)
            g = log_p - torch.logsumexp(neg_c_eps + f.unsqueeze(1), dim=0)
        return torch.exp(f.unsqueeze(1) + g.unsqueeze(0) + neg_c_eps)

    @torch.no_grad()
    def plan_otmpc(
        self,
        start: torch.Tensor,
        priors: torch.Tensor,          # (P, d)
        mrm_knot: torch.Tensor,        # (d,)
        obs_pos: torch.Tensor,
        obs_vel: torch.Tensor,
        obs_yaw: torch.Tensor,
        obs_size: torch.Tensor,
        cruise_speed: float,
        lane_y_min: float,
        lane_y_max: float,
        map_sdf: torch.Tensor | None,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, bool]:
        """Run GPU Algorithm 2 (SCD) OT-MPC and return ``(best_knot, mrm_triggered)``."""
        cfg = self.cfg
        n = cfg.n_particles
        m = cfg.n_proposals
        d = 2 * cfg.n_knots

        # Initialize N particles stratified from priors
        p_idx = torch.arange(n, device=self.device) % priors.shape[0]
        particles = priors[p_idx].clone()
        particles = torch.clamp(
            particles + 0.05 * torch.randn((n, d), generator=generator, device=self.device),
            -1.0,
            1.0,
        )

        m_global = max(0, min(m, int(round(cfg.global_ratio * m))))
        m_local = m - m_global
        local_idx = torch.arange(m_local, device=self.device) % n
        global_idx = torch.arange(m_global, device=self.device) % priors.shape[0]
        log_q = torch.full((n,), -math.log(n), dtype=torch.float32, device=self.device)

        for _ in range(cfg.n_iterations):
            local_prop = particles[local_idx] + cfg.sigma * torch.randn(
                (m_local, d), generator=generator, device=self.device,
            )
            if m_global > 0:
                global_prop = priors[global_idx] + cfg.global_sigma * torch.randn(
                    (m_global, d), generator=generator, device=self.device,
                )
                proposals = torch.cat([local_prop, global_prop], dim=0)
            else:
                proposals = local_prop

            costs, _ = self.evaluate_knots(
                start, proposals, obs_pos, obs_vel, obs_yaw, obs_size,
                cruise_speed, lane_y_min, lane_y_max, map_sdf, priors,
            )
            # Gibbs target weights (Eq. 13)
            logits = -cfg.beta * (costs - costs.min())
            log_p = logits - torch.logsumexp(logits, dim=0)

            # Squared Euclidean transport cost C_ij = 0.5 ||z_i - y_j||^2
            diff = particles.unsqueeze(1) - proposals.unsqueeze(0)  # (N, M, d)
            cost_c = 0.5 * (diff * diff).sum(dim=-1)  # (N, M)
            plan = self.sinkhorn_log_domain(cost_c, log_q, log_p)  # (N, M)
            row_sum = torch.clamp(plan.sum(dim=1, keepdim=True), min=1e-12)
            bary = (plan / row_sum) @ proposals  # (N, d)
            particles = torch.clamp((1.0 - cfg.eta) * particles + cfg.eta * bary, -1.0, 1.0)

        # Final safety gate & best-safe selection (single batched eval of N particles)
        p_costs, p_safe = self.evaluate_knots(
            start, particles, obs_pos, obs_vel, obs_yaw, obs_size,
            cruise_speed, lane_y_min, lane_y_max, map_sdf, priors,
        )
        if bool(p_safe.any()):
            best_i = int(torch.argmin(torch.where(p_safe, p_costs, torch.inf)))
            return particles[best_i], False
        return mrm_knot, True

    @torch.no_grad()
    def plan_mppi(
        self,
        start: torch.Tensor,
        priors: torch.Tensor,
        mrm_knot: torch.Tensor,
        obs_pos: torch.Tensor,
        obs_vel: torch.Tensor,
        obs_yaw: torch.Tensor,
        obs_size: torch.Tensor,
        cruise_speed: float,
        lane_y_min: float,
        lane_y_max: float,
        map_sdf: torch.Tensor | None,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, bool]:
        """Single-round batched GPU MPPI baseline."""
        cfg = self.cfg
        m = cfg.n_proposals
        d = 2 * cfg.n_knots
        mean = priors[0]
        noise = torch.randn((m, d), generator=generator, device=self.device)
        proposals = torch.clamp(mean.unsqueeze(0) + cfg.sigma * noise, -1.0, 1.0)
        costs, is_safe = self.evaluate_knots(
            start, proposals, obs_pos, obs_vel, obs_yaw, obs_size,
            cruise_speed, lane_y_min, lane_y_max, map_sdf, priors,
        )
        weights = torch.softmax(-cfg.beta * (costs - costs.min()), dim=0)
        updated = torch.clamp(weights @ proposals, -1.0, 1.0)
        u_cost, u_safe = self.evaluate_knots(
            start, updated.unsqueeze(0), obs_pos, obs_vel, obs_yaw, obs_size,
            cruise_speed, lane_y_min, lane_y_max, map_sdf, priors,
        )
        if bool(u_safe[0]):
            return updated, False
        if bool(is_safe.any()):
            best_i = int(torch.argmin(torch.where(is_safe, costs, torch.inf)))
            return proposals[best_i], False
        return mrm_knot, True

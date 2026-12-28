"""Fair aligned 72-minute KPI comparison: C++ OT-MPC vs real-vehicle iLQR.

Consumes the frozen 10 Hz base cache and the companion iLQR/Diffusion cache
produced by ``scripts/extract_hr_kpi_ilqr.py``.  On every moving frame
(``v >= 1.5 m/s``) where at least one real-vehicle iLQR channel is valid, it
runs three GPU C++17+CUDA OT-MPC configurations (``libotmpc.so``):

* ``OT-MPC-Main``       — one-stage Diffusion prior only (main gflags channel)
* ``OT-MPC-Redundancy`` — two-stage GuardModel prior only (redundancy channel)
* ``OT-MPC-Unified``    — Diffusion + GuardModel priors fused

and evaluates all five ``(40, 5) [x, y, yaw, v, kappa]`` base_link trajectories
with one identical 49t tractor+13m semi-trailer evaluator (same RK4 trailer ODE,
same 8-disc envelope, same filtered obstacles, same curved corridor SDF, same
comfort/jackknife definitions).

Outputs JSON + Chinese Markdown report.  Usage::

    /home/xfyai/miniforge3/envs/pred2plan_demo/bin/python scripts/eval_hr_kpi_otmpc_vs_ilqr.py \
        --base-cache /data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz \
        --ilqr-cache /data/datasets/AD_Datasets/HR/truck_20261214_ilqr_cache.npz \
        --lib-path /home/xfyai/workspace/projects/etd/cpp/build/libotmpc.so \
        --yaml cpp/adapters/gaeart/conf/robotruck_vehicle_param.yaml \
        --profile examples/foxglove_sample_113400/truck_20261214_profile.json \
        --out-json results/kpi_72min_otmpc_vs_ilqr.json \
        --out-md docs/KPI_72MIN_OTMPC_VS_ILQR.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT / "src"), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from extract_hr_kpi_ilqr import GUARD_REL_TIMES, TARGET_TIMES, wrap_angle  # noqa: E402

PLANNER_NAMES = [
    "iLQR-Main",
    "OT-MPC-Main",
    "iLQR-Redundancy",
    "OT-MPC-Redundancy",
    "OT-MPC-Unified",
]
OTMPC_INDICES = {"OT-MPC-Main": 1, "OT-MPC-Redundancy": 3, "OT-MPC-Unified": 4}
OTMPC_META_INDICES = {"OT-MPC-Main": 0, "OT-MPC-Redundancy": 1, "OT-MPC-Unified": 2}
ILQR_INDICES = {"iLQR-Main": 0, "iLQR-Redundancy": 2}


# ---------------------------------------------------------------------------
# Vehicle parameters & torch evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalParams:
    tractor_length: float = 7.5
    tractor_width: float = 3.056
    tractor_wheelbase: float = 4.475
    tractor_rear_overhang: float = 1.504
    hitch_offset: float = -0.326
    trailer_length: float = 13.0
    trailer_width: float = 2.55
    trailer_wheelbase: float = 8.095
    trailer_rear_overhang: float = 3.55
    a_min: float = -4.0
    a_max: float = 1.5
    max_hitch_angle_deg: float = 65.0
    dt: float = 0.1

    @property
    def tractor_disc_radius(self) -> float:
        return 0.5 * self.tractor_width

    @property
    def trailer_disc_radius(self) -> float:
        return 0.5 * self.trailer_width

    @property
    def disc_radii(self) -> np.ndarray:
        return np.array(
            [self.tractor_disc_radius] * 3 + [self.trailer_disc_radius] * 5,
            dtype=np.float32,
        )

    @property
    def tractor_disc_offsets(self) -> np.ndarray:
        lo = -self.tractor_rear_overhang + self.tractor_disc_radius
        hi = self.tractor_length - self.tractor_rear_overhang - self.tractor_disc_radius
        return np.linspace(lo, hi, 3, dtype=np.float32)

    @property
    def trailer_disc_offsets(self) -> np.ndarray:
        half_span = 0.5 * self.trailer_length - self.trailer_disc_radius
        return np.linspace(-half_span, half_span, 5, dtype=np.float32)

    @property
    def kingpin_to_trailer_center(self) -> float:
        return (
            self.trailer_wheelbase
            - 0.5 * self.trailer_length
            + self.trailer_rear_overhang
        )

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "EvalParams":
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        defaults = cls()
        return cls(
            tractor_length=float(raw.get("vehicle_length", defaults.tractor_length)),
            tractor_width=float(raw.get("vehicle_width", defaults.tractor_width)),
            tractor_wheelbase=float(raw.get("wheelbase", defaults.tractor_wheelbase)),
            tractor_rear_overhang=float(raw.get("rear_overhang", defaults.tractor_rear_overhang)),
            hitch_offset=float(raw.get("hitch_to_rear_axle", defaults.hitch_offset)),
            trailer_length=float(raw.get("trailer_length", defaults.trailer_length)),
            trailer_width=float(raw.get("trailer_width", defaults.trailer_width)),
            trailer_wheelbase=float(raw.get("trailer_wheelbase", defaults.trailer_wheelbase)),
            trailer_rear_overhang=float(
                raw.get("trailer_rear_overhang", defaults.trailer_rear_overhang),
            ),
            a_min=float(raw.get("a_min", defaults.a_min)),
            a_max=float(raw.get("a_max", defaults.a_max)),
            max_hitch_angle_deg=float(
                raw.get("max_hitch_angle_deg", defaults.max_hitch_angle_deg),
            ),
        )


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def trailer_yaw_rk4_torch(
    yaw1: torch.Tensor,       # (B, H)
    v: torch.Tensor,          # (B, H)
    yaw2_0: torch.Tensor,     # (B,)
    v0: torch.Tensor,         # (B,)
    dt: float,
    trailer_wheelbase: float,
    hitch_offset: float,
) -> torch.Tensor:            # (B, H)
    """Vectorized 4-stage RK4 trailer heading recursion (same as robotruck ODE)."""
    B, H = yaw1.shape
    yaw2 = yaw2_0
    out = []
    inv_l2 = 1.0 / trailer_wheelbase
    d_over_l2 = hitch_offset * inv_l2
    for t in range(H):
        yaw_prev = torch.zeros_like(yaw1[:, t]) if t == 0 else yaw1[:, t - 1]
        v_prev = v0 if t == 0 else v[:, t - 1]
        dth = wrap_angle_torch(yaw1[:, t] - yaw_prev)
        omega = dth / dt
        v_avg = 0.5 * (v_prev + v[:, t])

        def deriv(frac: float, th2: torch.Tensor) -> torch.Tensor:
            th1 = yaw_prev + frac * dth
            hitch = th1 - th2
            return v_avg * inv_l2 * torch.sin(hitch) - d_over_l2 * omega * torch.cos(hitch)

        k1 = deriv(0.0, yaw2)
        k2 = deriv(0.5, yaw2 + 0.5 * dt * k1)
        k3 = deriv(0.5, yaw2 + 0.5 * dt * k2)
        k4 = deriv(1.0, yaw2 + dt * k3)
        yaw2 = wrap_angle_torch(yaw2 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        out.append(yaw2)
    return torch.stack(out, dim=1)


def footprint_centers_torch(
    pos: torch.Tensor,    # (..., 2)
    yaw1: torch.Tensor,   # (...)
    yaw2: torch.Tensor,   # (...)
    params: EvalParams,
) -> torch.Tensor:        # (..., 8, 2)
    device, dtype = pos.device, pos.dtype
    c1 = torch.cos(yaw1)[..., None]
    s1 = torch.sin(yaw1)[..., None]
    trc_off = torch.as_tensor(params.tractor_disc_offsets, device=device, dtype=dtype)
    trc = torch.stack(
        [
            pos[..., 0:1] + c1 * trc_off,
            pos[..., 1:2] + s1 * trc_off,
        ],
        dim=-1,
    )  # (..., 3, 2)

    hitch_x = pos[..., 0:1] - params.hitch_offset * c1
    hitch_y = pos[..., 1:2] - params.hitch_offset * s1
    d_c = params.kingpin_to_trailer_center
    c2 = torch.cos(yaw2)[..., None]
    s2 = torch.sin(yaw2)[..., None]
    tr_center_x = hitch_x - d_c * c2
    tr_center_y = hitch_y - d_c * s2
    trl_off = torch.as_tensor(params.trailer_disc_offsets, device=device, dtype=dtype)
    trl = torch.stack(
        [
            tr_center_x + c2 * trl_off,
            tr_center_y + s2 * trl_off,
        ],
        dim=-1,
    )  # (..., 5, 2)
    return torch.cat([trc, trl], dim=-2)


def filter_ego_self_obstacles_torch(
    obs: torch.Tensor,       # (B, K, 7) [x, y, vx, vy, yaw, L, W]
    ego7: torch.Tensor,      # (B, 7) [px, py, yaw1, v, a, steer, yaw2]
    params: EvalParams,
) -> torch.Tensor:
    """Filter self-detections identical to the Python reference implementation."""
    device, dtype = obs.device, obs.dtype
    discs = footprint_centers_torch(ego7[:, :2], ego7[:, 2], ego7[:, 6], params)
    radii = torch.as_tensor(params.disc_radii, device=device, dtype=dtype)  # (8,)
    ox, oy = obs[..., 0], obs[..., 1]
    vx, vy = obs[..., 2], obs[..., 3]
    th = obs[..., 4]
    ol = torch.clamp(obs[..., 5], min=0.3)
    ow = torch.clamp(obs[..., 6], min=0.3)
    c, s = torch.cos(th), torch.sin(th)
    dx = discs[:, :, None, 0] - ox[:, None, :]
    dy = discs[:, :, None, 1] - oy[:, None, :]
    lx = dx * c[:, None, :] + dy * s[:, None, :]
    ly = -dx * s[:, None, :] + dy * c[:, None, :]
    qx = torch.abs(lx) - 0.5 * ol[:, None, :]
    qy = torch.abs(ly) - 0.5 * ow[:, None, :]
    outside = torch.hypot(torch.clamp(qx, min=0.0), torch.clamp(qy, min=0.0))
    inside = torch.minimum(torch.maximum(qx, qy), torch.zeros_like(qx))
    min_gap = ((outside + inside) - radii[None, :, None]).min(dim=1).values  # (B, K)
    rel_speed = torch.hypot(vx, vy)
    mask = (
        (min_gap < 0.05)
        & (rel_speed < 2.0)
        & (ox <= 500.0)
        & (oy <= 500.0)
    )
    out = obs.clone()
    out[..., 0] = torch.where(mask, torch.full_like(out[..., 0], 1e4), out[..., 0])
    out[..., 1] = torch.where(mask, torch.full_like(out[..., 1], 1e4), out[..., 1])
    out[..., 2] = torch.where(mask, torch.zeros_like(out[..., 2]), out[..., 2])
    out[..., 3] = torch.where(mask, torch.zeros_like(out[..., 3]), out[..., 3])
    return out


def build_segments_batch(
    centerlines: np.ndarray,   # (N, L, P, 2)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute padded centerline segments (a, b, mask) per frame."""
    n = centerlines.shape[0]
    per_frame: list[tuple[np.ndarray, np.ndarray]] = []
    max_s = 0
    for fi in range(n):
        cl = centerlines[fi]
        a_list, b_list = [], []
        for lane in cl:
            valid = np.all(np.isfinite(lane), axis=-1)
            pts = lane[valid]
            if len(pts) >= 2:
                a_list.append(pts[:-1])
                b_list.append(pts[1:])
        if a_list:
            a = np.concatenate(a_list, axis=0).astype(np.float32)
            b = np.concatenate(b_list, axis=0).astype(np.float32)
        else:
            a = np.zeros((0, 2), dtype=np.float32)
            b = np.zeros((0, 2), dtype=np.float32)
        per_frame.append((a, b))
        max_s = max(max_s, len(a))
    seg_a = np.zeros((n, max_s, 2), dtype=np.float32)
    seg_b = np.zeros((n, max_s, 2), dtype=np.float32)
    seg_mask = np.zeros((n, max_s), dtype=bool)
    for fi, (a, b) in enumerate(per_frame):
        s = len(a)
        if s:
            seg_a[fi, :s] = a
            seg_b[fi, :s] = b
            seg_mask[fi, :s] = True
    return seg_a, seg_b, seg_mask


def centerline_segments_one(centerlines: np.ndarray) -> np.ndarray | None:
    """Build ``(S, 4) [ax, ay, bx, by]`` segments for one frame."""
    a_list, b_list = [], []
    for lane in centerlines:
        valid = np.all(np.isfinite(lane), axis=-1)
        pts = lane[valid]
        if len(pts) >= 2:
            a_list.append(pts[:-1])
            b_list.append(pts[1:])
    if not a_list:
        return None
    a = np.concatenate(a_list, axis=0)
    b = np.concatenate(b_list, axis=0)
    segs = np.concatenate([a, b], axis=1).astype(np.float32)
    return np.ascontiguousarray(segs)


def evaluate_trajectories_batch(
    trajs: np.ndarray,          # (N, P, H, 5) [x, y, yaw, v, kappa] base_link
    ego: np.ndarray,            # (N, 5) [x_enu, y_enu, yaw_enu, speed, ax]
    hitch0: np.ndarray,         # (N,) yaw1 - yaw2 (rad)
    obs: np.ndarray,            # (N, K, 7)
    road_bounds: np.ndarray,    # (N, 2) [y_min, y_max]
    seg_a: np.ndarray,          # (N, S, 2)
    seg_b: np.ndarray,          # (N, S, 2)
    seg_mask: np.ndarray,       # (N, S)
    params: EvalParams,
    lane_half_width: float = 3.25,
    chunk_size: int = 32,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Vectorized identical 49t tractor-trailer evaluation for all planners."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    n, p, h, _ = trajs.shape
    dtype = torch.float32

    metric_keys = [
        "coll", "trl_coll", "trc_coll", "min_gap", "trl_gap", "trc_gap",
        "dac_ok", "dac_margin", "max_hitch_deg", "max_alat", "max_dkappa",
        "progress_4s",
    ]
    out = {k: np.empty((n, p), dtype=np.float32) for k in metric_keys}
    out["trailer_yaw"] = np.empty((n, p, h), dtype=np.float32)

    radii = torch.as_tensor(params.disc_radii, device=dev, dtype=dtype)
    times = torch.arange(1, h + 1, device=dev, dtype=dtype) * params.dt

    for lo in range(0, n, chunk_size):
        hi = min(lo + chunk_size, n)
        b = hi - lo
        traj_t = torch.from_numpy(trajs[lo:hi]).to(dev, dtype=dtype)  # (b,P,H,5)
        pos = traj_t[..., :2]
        yaw1 = traj_t[..., 2]
        vel = traj_t[..., 3]
        kappa = traj_t[..., 4]

        ego_np = ego[lo:hi]
        v0 = torch.from_numpy(ego_np[:, 3]).to(dev, dtype=dtype)
        ax0 = torch.clamp(
            torch.from_numpy(ego_np[:, 4]).to(dev, dtype=dtype),
            params.a_min, params.a_max,
        )
        h0 = torch.from_numpy(hitch0[lo:hi]).to(dev, dtype=dtype)
        ego7 = torch.zeros((b, 7), device=dev, dtype=dtype)
        ego7[:, 3] = v0
        ego7[:, 4] = ax0
        ego7[:, 6] = -h0

        # Trailer yaw via identical RK4 recursion along each tractor trajectory.
        yaw2 = trailer_yaw_rk4_torch(
            yaw1.reshape(b * p, h),
            vel.reshape(b * p, h),
            (-h0).repeat_interleave(p),
            v0.repeat_interleave(p),
            params.dt,
            params.trailer_wheelbase,
            params.hitch_offset,
        ).reshape(b, p, h)
        out["trailer_yaw"][lo:hi] = yaw2.cpu().numpy()

        discs = footprint_centers_torch(pos, yaw1, yaw2, params)  # (b,P,H,8,2)

        # Obstacles: same self-detection filter then CV extrapolation.
        obs_np = obs[lo:hi]
        obs_t = torch.from_numpy(obs_np).to(dev, dtype=dtype)
        obs_f = filter_ego_self_obstacles_torch(obs_t, ego7, params)
        obs_pos = obs_f[:, None, :, :2]  # (b,1,K,2)
        obs_vel = obs_f[:, None, :, 2:4]
        obs_yaw = obs_f[:, :, 4]         # (b,K)
        obs_size = torch.clamp(obs_f[:, :, 5:7], min=0.3)
        obs_traj = obs_pos[:, :, None, :, :] + times[None, None, :, None, None] * obs_vel[:, :, None, :, :]
        # (b,1,H,K,2)

        diff = discs[:, :, :, :, None, :] - obs_traj[:, :, :, None, :, :]
        # (b,P,H,8,K,2)
        c_o = torch.cos(obs_yaw)[:, None, None, None, :]
        s_o = torch.sin(obs_yaw)[:, None, None, None, :]
        lx = diff[..., 0] * c_o + diff[..., 1] * s_o
        ly = -diff[..., 0] * s_o + diff[..., 1] * c_o
        hx = 0.5 * obs_size[:, None, None, None, :, 0]
        hy = 0.5 * obs_size[:, None, None, None, :, 1]
        qx = torch.abs(lx) - hx
        qy = torch.abs(ly) - hy
        outside = torch.hypot(torch.clamp(qx, min=0.0), torch.clamp(qy, min=0.0))
        inside = torch.minimum(torch.maximum(qx, qy), torch.zeros_like(qx))
        gaps = (outside + inside) - radii[None, None, None, :, None]  # (b,P,H,8,K)

        trc_gap = gaps[:, :, :, :3, :].amin(dim=(2, 3, 4))
        trl_gap = gaps[:, :, :, 3:, :].amin(dim=(2, 3, 4))
        min_gap = torch.minimum(trc_gap, trl_gap)

        # Curved corridor SDF from route_centerlines, fallback to road_bounds.
        y_disc = discs[..., 1]
        ymin = torch.from_numpy(road_bounds[lo:hi, 0]).to(dev, dtype=dtype)[:, None, None, None]
        ymax = torch.from_numpy(road_bounds[lo:hi, 1]).to(dev, dtype=dtype)[:, None, None, None]
        rb_margin = torch.minimum(
            y_disc - radii[None, None, None, :] - ymin,
            ymax - (y_disc + radii[None, None, None, :]),
        )
        if seg_a.shape[1] > 0:
            a_t = torch.from_numpy(seg_a[lo:hi]).to(dev, dtype=dtype)   # (b,S,2)
            b_t = torch.from_numpy(seg_b[lo:hi]).to(dev, dtype=dtype)
            m_t = torch.from_numpy(seg_mask[lo:hi]).to(dev)             # (b,S)
            ab = b_t - a_t
            ab2 = torch.clamp((ab * ab).sum(dim=-1), min=1e-6)         # (b,S)
            # discs: (b,P,H,8,2), a: (b,1,1,1,S,2)
            d_a = discs[:, :, :, :, None, :] - a_t[:, None, None, None, :, :]
            proj = (d_a * ab[:, None, None, None, :, :]).sum(dim=-1)   # (b,P,H,8,S)
            tproj = torch.clamp(proj / ab2[:, None, None, None, :], 0.0, 1.0)
            closest = a_t[:, None, None, None, :, :] + tproj[..., None] * ab[:, None, None, None, :, :]
            dist = torch.linalg.norm(discs[:, :, :, :, None, :] - closest, dim=-1)
            dist = torch.where(m_t[:, None, None, None, :], dist, torch.full_like(dist, 1e9))
            min_d = dist.amin(dim=-1)                                  # (b,P,H,8)
            corridor_margin = lane_half_width - min_d - radii[None, None, None, :]
            has_seg = m_t.any(dim=1)[:, None, None, None]
            margins = torch.where(has_seg, corridor_margin, rb_margin)
        else:
            margins = rb_margin
        dac_margin = margins.amin(dim=(2, 3))

        max_hitch_deg = torch.abs(wrap_angle_torch(yaw1 - yaw2)).amax(dim=2) * (180.0 / math.pi)
        max_alat = torch.abs(vel * vel * kappa).amax(dim=2)
        if h > 1:
            max_dkappa = torch.abs(torch.diff(kappa, dim=2)).amax(dim=2)
        else:
            max_dkappa = torch.zeros((b, p), device=dev, dtype=dtype)
        seg_len = torch.linalg.norm(torch.diff(pos, dim=2), dim=-1).sum(dim=2)
        seg_len = seg_len + torch.linalg.norm(pos[:, :, 0, :], dim=-1)
        progress = seg_len

        out["trc_gap"][lo:hi] = trc_gap.cpu().numpy()
        out["trl_gap"][lo:hi] = trl_gap.cpu().numpy()
        out["min_gap"][lo:hi] = min_gap.cpu().numpy()
        out["coll"][lo:hi] = (min_gap < 0.0).float().cpu().numpy()
        out["trl_coll"][lo:hi] = (trl_gap < 0.0).float().cpu().numpy()
        out["trc_coll"][lo:hi] = (trc_gap < 0.0).float().cpu().numpy()
        out["dac_margin"][lo:hi] = dac_margin.cpu().numpy()
        out["dac_ok"][lo:hi] = (dac_margin >= 0.0).float().cpu().numpy()
        out["max_hitch_deg"][lo:hi] = max_hitch_deg.cpu().numpy()
        out["max_alat"][lo:hi] = max_alat.cpu().numpy()
        out["max_dkappa"][lo:hi] = max_dkappa.cpu().numpy()
        out["progress_4s"][lo:hi] = progress.cpu().numpy()

    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate_planner_metrics(
    eval_out: dict[str, np.ndarray],
    planner_idx: int,
    mask: np.ndarray,
    mrm: np.ndarray | None = None,
    elapsed_ms: np.ndarray | None = None,
) -> dict:
    """Aggregate per-frame metrics for one planner on a boolean frame mask."""
    n = int(np.sum(mask))
    if n == 0:
        return {"n_frames": 0}
    idx = np.flatnonzero(mask)

    def vals(key: str) -> np.ndarray:
        return np.asarray(eval_out[key][idx, planner_idx], dtype=np.float64)

    coll = vals("coll")
    trl_coll = vals("trl_coll")
    trc_coll = vals("trc_coll")
    trl_gap = vals("trl_gap")
    trc_gap = vals("trc_gap")
    dac_ok = vals("dac_ok")
    hitch = vals("max_hitch_deg")
    alat = vals("max_alat")
    dkappa = vals("max_dkappa")
    progress = vals("progress_4s")

    res = {
        "n_frames": n,
        "coll_rate": float(np.mean(coll)),
        "trl_coll_rate": float(np.mean(trl_coll)),
        "trc_coll_rate": float(np.mean(trc_coll)),
        "trl_gap_p10": float(np.percentile(trl_gap, 10)),
        "trl_gap_p50": float(np.percentile(trl_gap, 50)),
        "trc_gap_p10": float(np.percentile(trc_gap, 10)),
        "trc_gap_p50": float(np.percentile(trc_gap, 50)),
        "trl_unsafe_05_rate": float(np.mean(trl_gap < 0.5)),
        "dac_ok_rate": float(np.mean(dac_ok)),
        "max_hitch_p95_deg": float(np.percentile(hitch, 95)),
        "max_hitch_max_deg": float(np.max(hitch)),
        "hitch_gt65_rate": float(np.mean(hitch > 65.0)),
        "max_alat_p95": float(np.percentile(alat, 95)),
        "alat_gt2_rate": float(np.mean(alat > 2.0)),
        "max_dkappa_p95": float(np.percentile(dkappa, 95)),
        "dkappa_gt0025_rate": float(np.mean(dkappa > 0.025)),
        "progress_4s_mean": float(np.mean(progress)),
    }
    if mrm is not None:
        res["mrm_rate"] = float(np.mean(np.asarray(mrm)[idx] > 0))
    else:
        res["mrm_rate"] = None
    if elapsed_ms is not None:
        ms = np.asarray(elapsed_ms)[idx]
        res["elapsed_ms_mean"] = float(np.mean(ms))
        res["elapsed_ms_p95"] = float(np.percentile(ms, 95))
    else:
        res["elapsed_ms_mean"] = None
        res["elapsed_ms_p95"] = None
    return res


def _fmt_pct(x: float | None) -> str:
    return "-" if x is None else f"{100.0 * x:.2f}%"


def _fmt(x: float | None, nd: int = 2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _delta_text(ilqr: dict, ot: dict, key: str, scale: float = 1.0, unit: str = "", nd: int = 2) -> str:
    a = ilqr.get(key)
    b = ot.get(key)
    if a is None or b is None:
        return "-"
    d = (b - a) * scale
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.{nd}f}{unit}"


def _winner(ilqr: dict, ot: dict, key: str, higher_better: bool = False) -> str:
    a, b = ilqr.get(key), ot.get(key)
    if a is None or b is None:
        return "-"
    if abs(b - a) < 1e-12:
        return "持平"
    if higher_better:
        return "OT-MPC 优" if b > a else "iLQR 优"
    return "OT-MPC 优" if b < a else "iLQR 优"


def render_subset_table(planners: dict[str, dict]) -> str:
    header = (
        "| 规划器 | 帧数 | 碰撞率 | 挂车碰撞率 | 车头碰撞率 | 挂车间隙P10/P50 (m) | "
        "车头间隙P10/P50 (m) | 挂车<0.5m率 | DAC通过率 | 折尾P95/max (°) | >65°率 | "
        "横向加速度P95 (m/s²) | >2.0率 | dκ P95 (1/m) | >0.025率 | 4s弧长 (m) | "
        "MRM率 | 耗时均值/P95 (ms) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for name, m in planners.items():
        lines.append(
            f"| {name} | {m.get('n_frames', 0)} | {_fmt_pct(m.get('coll_rate'))} | "
            f"{_fmt_pct(m.get('trl_coll_rate'))} | {_fmt_pct(m.get('trc_coll_rate'))} | "
            f"{_fmt(m.get('trl_gap_p10'))}/{_fmt(m.get('trl_gap_p50'))} | "
            f"{_fmt(m.get('trc_gap_p10'))}/{_fmt(m.get('trc_gap_p50'))} | "
            f"{_fmt_pct(m.get('trl_unsafe_05_rate'))} | {_fmt_pct(m.get('dac_ok_rate'))} | "
            f"{_fmt(m.get('max_hitch_p95_deg'), 1)}/{_fmt(m.get('max_hitch_max_deg'), 1)} | "
            f"{_fmt_pct(m.get('hitch_gt65_rate'))} | {_fmt(m.get('max_alat_p95'))} | "
            f"{_fmt_pct(m.get('alat_gt2_rate'))} | {_fmt(m.get('max_dkappa_p95'), 4)} | "
            f"{_fmt_pct(m.get('dkappa_gt0025_rate'))} | {_fmt(m.get('progress_4s_mean'))} | "
            f"{_fmt_pct(m.get('mrm_rate'))} | "
            f"{_fmt(m.get('elapsed_ms_mean'), 2)}/{_fmt(m.get('elapsed_ms_p95'), 2)} |"
        )
    return "\n".join(lines)


def _pair_analysis_text(label: str, ilqr: dict, ot: dict) -> str:
    if ilqr.get("n_frames", 0) == 0 or ot.get("n_frames", 0) == 0:
        return f"- **{label}**：无有效配对帧。"
    return (
        f"- **{label}**（N={ilqr['n_frames']}）："
        f"碰撞率 {_fmt_pct(ilqr['coll_rate'])} → {_fmt_pct(ot['coll_rate'])}"
        f"（{_winner(ilqr, ot, 'coll_rate')}，Δ={_delta_text(ilqr, ot, 'coll_rate', 100, 'pp')}）；"
        f"挂车碰撞率 {_fmt_pct(ilqr['trl_coll_rate'])} → {_fmt_pct(ot['trl_coll_rate'])}"
        f"（{_winner(ilqr, ot, 'trl_coll_rate')}）；"
        f"DAC通过率 {_fmt_pct(ilqr['dac_ok_rate'])} → {_fmt_pct(ot['dac_ok_rate'])}"
        f"（{_winner(ilqr, ot, 'dac_ok_rate', higher_better=True)}）；"
        f"挂车间隙P10 {_fmt(ilqr['trl_gap_p10'])} → {_fmt(ot['trl_gap_p10'])} m"
        f"（{_winner(ilqr, ot, 'trl_gap_p10', higher_better=True)}）；"
        f"折尾P95 {_fmt(ilqr['max_hitch_p95_deg'], 1)}° → {_fmt(ot['max_hitch_p95_deg'], 1)}°"
        f"（{_winner(ilqr, ot, 'max_hitch_p95_deg')}）；"
        f"横向加速度P95 {_fmt(ilqr['max_alat_p95'])} → {_fmt(ot['max_alat_p95'])} m/s²"
        f"（{_winner(ilqr, ot, 'max_alat_p95')}）；"
        f"dκ P95 {_fmt(ilqr['max_dkappa_p95'], 4)} → {_fmt(ot['max_dkappa_p95'], 4)}"
        f"（{_winner(ilqr, ot, 'max_dkappa_p95')}）；"
        f"4s弧长 {_fmt(ilqr['progress_4s_mean'])} → {_fmt(ot['progress_4s_mean'])} m"
        f"（{_winner(ilqr, ot, 'progress_4s_mean', higher_better=True)}）；"
        f"MRM={_fmt_pct(ot.get('mrm_rate'))}，耗时均值={_fmt(ot.get('elapsed_ms_mean'))} ms。"
    )


def render_markdown(result: dict) -> str:
    meta = result["meta"]
    ds = result["data_summary"]
    sc = result["solver_config"]
    rk = result["trailer_rk4_validation"]
    groups = result["groups"]
    highlights = result["slice_highlights"]
    slice_metrics = result["slice_metrics"]

    lines: list[str] = []
    lines.append("# 72 分钟全 KPI 路线：OT-MPC vs 实车 iLQR 定量对比报告")
    lines.append("")
    lines.append(
        f"数据源：`{meta['base_cache']}`（冻结基线缓存）与伴随缓存 `{meta['ilqr_cache']}`；"
        f"记录目录 `{meta['records_dir']}`；共 {ds['num_slices']} 切片 / "
        f"{ds['total_frames']} 帧（10 Hz，约 {ds['duration_min']:.1f} 分钟）。"
    )
    lines.append("")
    lines.append("## 1. 口径说明")
    lines.append("")
    lines.append(
        "- **时间与坐标对齐**：以冻结基线缓存 10 Hz `timestamps` 为唯一时间轴，对每个 `ad.record` 的规划 Topic 做最近邻对齐，"
        "时间差 `> 0.5 s` 判为无效。实车 iLQR 的 `ADCTrajectory` 由 ENU 用对应帧自车位姿 `(x_enu, y_enu, yaw_enu)` 变换至 `base_link`，"
        "线性/解包角重采样到 `t = 0.1..4.0 s` 共 40 步；一段式 Diffusion 轨迹原生在 `base_link`，取每条轨迹前 8 点 `0.5..4.0 s`，"
        "并把 `selected_mode` 重排到 mode 0。"
    )
    lines.append(
        f"- **坐标自检**：主通道首点距原点 P50={ds['coord_check']['main_p50']:.4f} m / P95={ds['coord_check']['main_p95']:.4f} m；"
        f"备通道首点距原点 P50={ds['coord_check']['red_p50']:.4f} m / P95={ds['coord_check']['red_p95']:.4f} m，"
        "证明 ENU→`base_link` 旋转符号正确（若反向会飞出数百米）。"
    )
    lines.append(
        f"- **覆盖率**：主 iLQR 有效 {ds['coverage']['main_valid']} 帧（行驶帧 {ds['coverage']['main_valid_moving']}）；"
        f"备 iLQR 有效 {ds['coverage']['red_valid']} 帧（行驶帧 {ds['coverage']['red_valid_moving']}）；"
        f"Diffusion 有效 {ds['coverage']['diff_valid']} 帧；双通道共同有效行驶帧 {ds['coverage']['common_moving']}。"
    )
    lines.append(
        "- **统一 49t 牵引半挂评测器**：5 条轨迹全部经过同一评测函数：同一份经 `filter_ego_self_obstacles` 过滤后的障碍物（按恒定速度 CV 外推 40 步）、"
        "同一初始铰接角 `yaw2_0 = -hitch_0`、同一套 `robotruck` RK4 挂车 ODE（`L2=8.095 m, hitch_offset=-0.326 m`）递推 13 m 挂车航向、"
        "同一 8 圆碰撞包络（3 车头 `r=1.528 m` + 5 挂车 `r=1.275 m`）对精确 2D OBB SDF、"
        "同一 2D 弯曲走廊 SDF（`lane_half_width=3.25 m`，由 `route_centerlines` 生成；无中心线时回退 `road_bounds`）。"
    )
    lines.append(
        "- **舒适度与红线指标**：`max_hitch_deg = max |wrap(yaw1-yaw2)|`；`max_alat = max |v²·κ|`（iLQR 的 `κ` 直接来自 "
        "`ADCTrajectory.path_point.kappa`，与 OT-MPC 输出 `pt.kappa` 同口径）；`max_dkappa = max |diff(κ)|`；"
        "`progress_4s` 为 4 秒轨迹弧长（含从原点到首点段）；`mrm_rate` 与 `elapsed_ms` 仅 OT-MPC 具备。"
    )
    lines.append(
        "- **诚实口径声明**：离线缓存评测的障碍物采用 CV 外推，不含 `agent_prediction_debug` 神经网络预测表；"
        "该预测表已在 113400 实车 GaeaRT 回灌验证。本报告衡量的是同一离线评测基准下的公平轨迹对比，不等价于完整闭环实车回灌。"
    )
    lines.append("")
    lines.append("## 2. OT-MPC 配置与对比对象")
    lines.append("")
    lines.append(
        f"- **求解器**：`libotmpc.so`（C++17+CUDA），参数 YAML `{meta['yaml']}`；"
        f"`n_particles={sc['n_particles']}, n_proposals={sc['n_proposals']}, n_iterations={sc['n_iterations']}, "
        f"lane_half_width={sc['lane_half_width']}, filter_self_obs={sc['filter_self_obs']}`。"
    )
    lines.append(
        "- **三个 OT-MPC 变体**：`OT-MPC-Main` 仅喂一段式 Diffusion 多模态先验（对应 `otmpc_main_gflags.conf`）；"
        "`OT-MPC-Redundancy` 仅喂两段式 GuardModel 先验（对应 `otmpc_redundancy_gflags.conf`）；"
        "`OT-MPC-Unified` 同时喂 Diffusion + GuardModel 先验（统一主备融合）。"
    )
    lines.append("- **两个实车基线**：`iLQR-Main`（`/hirain/planning/main_trajectory`）与 `iLQR-Redundancy`（`/hirain/planning/redundency_trajectory`）。")
    lines.append(
        f"- **挂车 RK4 自洽校验**：OT-MPC 输出 `trailer_yaw` 与评测器独立 RK4 递推对比，"
        f"最大偏差 {rk['max_abs_deg']:.4f}°，均值偏差 {rk['mean_abs_deg']:.4f}°，P95 偏差 {rk['p95_abs_deg']:.4f}°。"
    )
    lines.append("")
    lines.append("## 3. 三大子集定量对比")
    lines.append("")
    lines.append(
        "分组口径：Main 组 = `main_ilqr_valid & v>=1.5`；Redundancy 组 = `red_ilqr_valid & v>=1.5`；"
        "Common 组 = `main_ilqr_valid & red_ilqr_valid & v>=1.5`。每个分组内再分："
        "全路线行驶帧（All Moving）、近障碍交互帧（`min_obs_dist<=35 m`）、Top-10 高难弯道切片。"
    )
    lines.append("")
    subset_titles = {
        "all_moving": "全路线行驶帧（All Moving）",
        "close_obstacle": "近障碍交互帧（Close-Obstacle，≤35 m）",
        "top10_hard": "Top-10 高难弯道切片",
    }
    for gname in ("Main", "Redundancy", "Common"):
        g = groups[gname]
        lines.append(f"### 3.{('Main','Redundancy','Common').index(gname) + 1} {gname} 组（{g['description']}）")
        lines.append("")
        for skey in ("all_moving", "close_obstacle", "top10_hard"):
            sub = g["subsets"][skey]
            lines.append(f"#### {subset_titles[skey]}（配对帧 N={sub['n_frames']}）")
            lines.append("")
            lines.append(render_subset_table(sub["planners"]))
            lines.append("")
    lines.append("## 4. 主/备双通道胜负分析")
    lines.append("")
    lines.append("### 4.1 主通道：iLQR-Main vs OT-MPC-Main")
    lines.append("")
    for skey in ("all_moving", "close_obstacle", "top10_hard"):
        sub = groups["Main"]["subsets"][skey]
        lines.append(_pair_analysis_text(
            subset_titles[skey],
            sub["planners"]["iLQR-Main"],
            sub["planners"]["OT-MPC-Main"],
        ))
    lines.append("")
    lines.append("### 4.2 备通道：iLQR-Redundancy vs OT-MPC-Redundancy")
    lines.append("")
    for skey in ("all_moving", "close_obstacle", "top10_hard"):
        sub = groups["Redundancy"]["subsets"][skey]
        lines.append(_pair_analysis_text(
            subset_titles[skey],
            sub["planners"]["iLQR-Redundancy"],
            sub["planners"]["OT-MPC-Redundancy"],
        ))
    lines.append("")
    lines.append("### 4.3 双通道 Common 组与统一融合")
    lines.append("")
    for skey in ("all_moving", "close_obstacle", "top10_hard"):
        sub = groups["Common"]["subsets"][skey]
        p = sub["planners"]
        lines.append(_pair_analysis_text(
            f"{subset_titles[skey]} · 主通道",
            p["iLQR-Main"], p["OT-MPC-Main"],
        ))
        lines.append(_pair_analysis_text(
            f"{subset_titles[skey]} · 备通道",
            p["iLQR-Redundancy"], p["OT-MPC-Redundancy"],
        ))
        lines.append(_pair_analysis_text(
            f"{subset_titles[skey]} · 统一融合 vs 主 iLQR",
            p["iLQR-Main"], p["OT-MPC-Unified"],
        ))
        lines.append(_pair_analysis_text(
            f"{subset_titles[skey]} · 统一融合 vs 备 iLQR",
            p["iLQR-Redundancy"], p["OT-MPC-Unified"],
        ))
    lines.append("")
    lines.append("## 5. 切片级明细")
    lines.append("")
    lines.append("### 5.1 Top-10 高难弯道切片（来自 profile）")
    lines.append("")
    lines.append(_render_slice_table(highlights["top10_hard"], slice_metrics))
    lines.append("")
    lines.append("### 5.2 OT-MPC 提升最大的 5 个切片")
    lines.append("")
    lines.append(_render_slice_table(highlights["top5_improvement"], slice_metrics))
    lines.append("")
    lines.append("### 5.3 iLQR 占优或 OT-MPC MRM/间隙偏紧的 5 个待查切片")
    lines.append("")
    lines.append(_render_slice_table(highlights["top5_investigate"], slice_metrics))
    lines.append("")
    lines.append("切片表口径：Main 组配对行驶帧（`main_ilqr_valid & v>=1.5`）；列出 `iLQR-Main` 与 `OT-MPC-Main` 的碰撞率、挂车碰撞率、DAC 通过率、挂车/车头间隙 P10、4s 弧长，以及 OT-MPC 的 MRM 率与耗时。")
    lines.append("")
    lines.append("## 6. 局限性与后续验证")
    lines.append("")
    lines.append(
        "- 离线障碍物预测为 CV 外推，不含 `agent_prediction_debug` 神经网络预测；在近障碍/动态交互帧上，OT-MPC 与 iLQR 的相对优劣可能随预测器变化。"
    )
    lines.append(
        "- 本报告为开环轨迹评测，未包含实车控制跟踪误差与完整闭环反馈；最终上线仍需在 GaeaRT / 实车回灌中复验。"
    )
    lines.append(
        "- iLQR 轨迹的 `v/kappa` 直接取自实车 `ADCTrajectory.path_point.kappa` 与 `trajectory_point.v`，与 OT-MPC 输出字段一一对应；"
        "但实车 iLQR 与离线 OT-MPC 的规划时刻/延迟不完全一致，属于数据源固有差异。"
    )
    lines.append("")
    return "\n".join(lines)


def _render_slice_table(slice_ids: list[str], slice_metrics: dict) -> str:
    header = (
        "| 切片 | 行驶帧 | iLQR碰撞% | OT碰撞% | iLQR挂车碰撞% | OT挂车碰撞% | "
        "iLQR DAC% | OT DAC% | iLQR挂车P10 | OT挂车P10 | iLQR车头P10 | OT车头P10 | "
        "iLQR 4s弧长 | OT 4s弧长 | OT MRM% | OT耗时ms | 改进分 |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for sid in slice_ids:
        sm = slice_metrics.get(sid, {})
        il = sm.get("iLQR-Main", {})
        ot = sm.get("OT-MPC-Main", {})
        if not il or il.get("n_frames", 0) == 0:
            lines.append(f"| {sid} | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        score = sm.get("improvement_score", 0.0)
        lines.append(
            f"| {sid} | {il['n_frames']} | {100*il['coll_rate']:.2f} | {100*ot['coll_rate']:.2f} | "
            f"{100*il['trl_coll_rate']:.2f} | {100*ot['trl_coll_rate']:.2f} | "
            f"{100*il['dac_ok_rate']:.2f} | {100*ot['dac_ok_rate']:.2f} | "
            f"{il['trl_gap_p10']:.2f} | {ot['trl_gap_p10']:.2f} | "
            f"{il['trc_gap_p10']:.2f} | {ot['trc_gap_p10']:.2f} | "
            f"{il['progress_4s_mean']:.2f} | {ot['progress_4s_mean']:.2f} | "
            f"{100*(ot.get('mrm_rate') or 0.0):.2f} | {ot.get('elapsed_ms_mean') or 0.0:.2f} | "
            f"{score:.2f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-cache", default="/data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz",
    )
    parser.add_argument(
        "--ilqr-cache", default="/data/datasets/AD_Datasets/HR/truck_20261214_ilqr_cache.npz",
    )
    parser.add_argument(
        "--lib-path", default="/home/xfyai/workspace/projects/etd/cpp/build/libotmpc.so",
    )
    parser.add_argument(
        "--yaml", default="cpp/adapters/gaeart/conf/robotruck_vehicle_param.yaml",
    )
    parser.add_argument(
        "--profile", default="examples/foxglove_sample_113400/truck_20261214_profile.json",
    )
    parser.add_argument("--out-json", default="results/kpi_72min_otmpc_vs_ilqr.json")
    parser.add_argument("--out-md", default="docs/KPI_72MIN_OTMPC_VS_ILQR.md")
    parser.add_argument("--lane-half-width", type=float, default=3.25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base_path = Path(args.base_cache)
    ilqr_path = Path(args.ilqr_cache)
    yaml_path = Path(args.yaml)
    profile_path = Path(args.profile)

    base = np.load(base_path, allow_pickle=False)
    ilqr = np.load(ilqr_path, allow_pickle=False)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    params = EvalParams.from_yaml(yaml_path)

    slice_ids = np.asarray(base["slice_ids"]).astype(str)
    offsets = np.asarray(base["slice_offsets"], dtype=np.int64)
    timestamps = np.asarray(base["timestamps"], dtype=np.float64)
    ego = np.asarray(base["ego"], dtype=np.float32)
    hitch_fused = np.asarray(base["trailer_hitch_fused"], dtype=np.float32)
    guard_all = np.asarray(base["guard_traj"], dtype=np.float32)
    obs_all = np.asarray(base["obstacles"], dtype=np.float32)
    road_all = np.asarray(base["road_bounds"], dtype=np.float32)
    cl_all = np.asarray(base["route_centerlines"], dtype=np.float32)

    if not np.array_equal(np.asarray(ilqr["timestamps"]), timestamps):
        raise ValueError("Companion iLQR cache timestamps do not match base cache")

    main_traj_all = np.asarray(ilqr["main_ilqr_traj"], dtype=np.float32)
    main_valid_all = np.asarray(ilqr["main_ilqr_valid"], dtype=bool)
    red_traj_all = np.asarray(ilqr["red_ilqr_traj"], dtype=np.float32)
    red_valid_all = np.asarray(ilqr["red_ilqr_valid"], dtype=bool)
    diff_traj_all = np.asarray(ilqr["diff_traj"], dtype=np.float32)
    diff_n_modes_all = np.asarray(ilqr["diff_n_modes"], dtype=np.int32)
    diff_valid_all = np.asarray(ilqr["diff_valid"], dtype=bool)
    n_total = len(timestamps)

    # Map each frame to its slice id.
    frame_slice_id = np.empty((n_total,), dtype=slice_ids.dtype)
    for si, sid in enumerate(slice_ids):
        frame_slice_id[int(offsets[si]) : int(offsets[si + 1])] = sid

    # Data summary / coordinate self-check.
    def _coord_check(traj: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
        if not np.any(valid):
            return float("nan"), float("nan")
        d = np.linalg.norm(traj[valid, 0, :2].astype(np.float64), axis=-1)
        return float(np.percentile(d, 50)), float(np.percentile(d, 95))

    main_p50, main_p95 = _coord_check(main_traj_all, main_valid_all)
    red_p50, red_p95 = _coord_check(red_traj_all, red_valid_all)
    moving_all = ego[:, 3] >= 1.5
    obs_dist_all = np.min(np.linalg.norm(obs_all[:, :, :2], axis=-1), axis=1)
    guard_valid_all = np.all(np.isfinite(guard_all), axis=(1, 2))
    data_summary = {
        "num_slices": int(len(slice_ids)),
        "total_frames": int(n_total),
        "duration_min": round(float(n_total) / 600.0, 1),
        "coord_check": {
            "main_p50": main_p50, "main_p95": main_p95,
            "red_p50": red_p50, "red_p95": red_p95,
        },
        "coverage": {
            "main_valid": int(np.sum(main_valid_all)),
            "main_valid_moving": int(np.sum(main_valid_all & moving_all)),
            "red_valid": int(np.sum(red_valid_all)),
            "red_valid_moving": int(np.sum(red_valid_all & moving_all)),
            "diff_valid": int(np.sum(diff_valid_all)),
            "diff_valid_moving": int(np.sum(diff_valid_all & moving_all)),
            "guard_valid": int(np.sum(guard_valid_all)),
            "guard_valid_moving": int(np.sum(guard_valid_all & moving_all)),
            "common_moving": int(np.sum(main_valid_all & red_valid_all & moving_all)),
        },
    }
    print("Data summary:", json.dumps(data_summary, ensure_ascii=False))

    # Frames to run OT-MPC: moving & (main valid | red valid).
    run_mask = moving_all & (main_valid_all | red_valid_all)
    run_global = np.flatnonzero(run_mask)
    n_run = len(run_global)
    print(f"Running OT-MPC on {n_run} moving paired frames ...")
    if n_run == 0:
        raise RuntimeError("No valid moving frames to evaluate")

    from etd.planning.adapters.cpp_solver import CppOTMPCSolver

    solver_kwargs = dict(
        is_truck=True,
        yaml_path=str(yaml_path),
        n_particles=12,
        n_proposals=128,
        n_iterations=4,
        seed=args.seed,
        lib_path=str(args.lib_path),
    )
    solver_main = CppOTMPCSolver(**solver_kwargs)
    solver_red = CppOTMPCSolver(**solver_kwargs)
    solver_uni = CppOTMPCSolver(**solver_kwargs)

    h = 40
    ilqr_trajs = np.zeros((n_run, 2, h, 5), dtype=np.float32)
    ot_trajs = np.zeros((n_run, 3, h, 5), dtype=np.float32)
    ot_trailer_yaw = np.zeros((n_run, 3, h), dtype=np.float32)
    ot_mrm = np.zeros((n_run, 3), dtype=np.int32)
    ot_ms = np.zeros((n_run, 3), dtype=np.float32)
    ot_filtered = np.zeros((n_run, 3), dtype=np.int32)

    t0 = time.perf_counter()
    for i, fi in enumerate(run_global):
        v0 = float(ego[fi, 3])
        ax0 = float(np.clip(ego[fi, 4], params.a_min, params.a_max))
        h0 = float(hitch_fused[fi])
        ego7 = np.array([0.0, 0.0, 0.0, v0, ax0, 0.0, -h0], dtype=np.float32)

        obs_raw = obs_all[fi]
        d_obs = np.hypot(obs_raw[:, 0], obs_raw[:, 1])
        obs_solver = np.ascontiguousarray(obs_raw[d_obs <= 85.0], dtype=np.float32)

        y_min, y_max = float(road_all[fi, 0]), float(road_all[fi, 1])
        segs = centerline_segments_one(cl_all[fi])
        if segs is not None:
            segs = segs[:512]

        # Priors.
        diff_ok = bool(diff_valid_all[fi])
        diff_prior = None
        if diff_ok:
            nm = int(diff_n_modes_all[fi])
            nm = max(0, min(nm, diff_traj_all.shape[1]))
            if nm > 0:
                diff_prior = np.ascontiguousarray(diff_traj_all[fi, :nm], dtype=np.float32)
        guard_ok = bool(guard_valid_all[fi])
        guard_prior = (
            np.ascontiguousarray(guard_all[fi][None, :, :], dtype=np.float32)
            if guard_ok
            else None
        )

        def _plan(solver, prior: np.ndarray | None, cruise: float):
            traj_out, meta = solver.plan(
                ego7=ego7,
                cruise_speed=cruise,
                obstacles=obs_solver if len(obs_solver) > 0 else None,
                e2e_waypoints=prior,
                e2e_rel_times=GUARD_REL_TIMES.astype(np.float32) if prior is not None else None,
                centerline_segments=segs,
                external_sdf=None,
                lane_y_bounds=(y_min, y_max),
                lane_half_width=args.lane_half_width,
                filter_self_obs=True,
            )
            return traj_out, meta

        cruise_main = (
            max(v0, float(np.max(diff_prior[0, :, 3]))) if diff_prior is not None else v0
        )
        cruise_red = (
            max(v0, float(np.max(guard_prior[0, :, 3]))) if guard_prior is not None else v0
        )
        cruise_uni = max(cruise_main, cruise_red)

        # OT-MPC-Main: Diffusion only.
        traj_m, meta_m = _plan(solver_main, diff_prior, cruise_main)
        # OT-MPC-Redundancy: GuardModel only.
        traj_r, meta_r = _plan(solver_red, guard_prior, cruise_red)
        # OT-MPC-Unified: Diffusion + GuardModel.
        priors_u = []
        if diff_prior is not None:
            priors_u.append(diff_prior)
        if guard_prior is not None:
            priors_u.append(guard_prior)
        unified_prior = np.concatenate(priors_u, axis=0) if priors_u else None
        traj_u, meta_u = _plan(solver_uni, unified_prior, cruise_uni)

        for k, (tr, meta) in enumerate(((traj_m, meta_m), (traj_r, meta_r), (traj_u, meta_u))):
            ot_trajs[i, k, :, 0] = tr[:, 1]
            ot_trajs[i, k, :, 1] = tr[:, 2]
            ot_trajs[i, k, :, 2] = tr[:, 3]
            ot_trajs[i, k, :, 3] = tr[:, 4]
            ot_trajs[i, k, :, 4] = tr[:, 6]
            ot_trailer_yaw[i, k] = tr[:, 7]
            ot_mrm[i, k] = 1 if meta["mrm_triggered"] else 0
            ot_ms[i, k] = float(meta["elapsed_ms"])
            ot_filtered[i, k] = int(meta["filtered_self_obstacles"])

        ilqr_trajs[i, 0] = main_traj_all[fi] if main_valid_all[fi] else 0.0
        ilqr_trajs[i, 1] = red_traj_all[fi] if red_valid_all[fi] else 0.0

        if (i + 1) % 1000 == 0 or (i + 1) == n_run:
            print(
                f"  [{i + 1}/{n_run}] elapsed={time.perf_counter() - t0:.1f}s "
                f"last_ms=({meta_m['elapsed_ms']:.2f},{meta_r['elapsed_ms']:.2f},{meta_u['elapsed_ms']:.2f})"
            )

    solver_main.close()
    solver_red.close()
    solver_uni.close()
    print(f"OT-MPC planning done in {time.perf_counter() - t0:.1f}s")

    # Assemble 5 planner trajectories for identical evaluation.
    trajs = np.zeros((n_run, 5, h, 5), dtype=np.float32)
    trajs[:, 0] = ilqr_trajs[:, 0]
    trajs[:, 1] = ot_trajs[:, 0]
    trajs[:, 2] = ilqr_trajs[:, 1]
    trajs[:, 3] = ot_trajs[:, 1]
    trajs[:, 4] = ot_trajs[:, 2]

    ego_run = ego[run_global]
    hitch_run = hitch_fused[run_global]
    obs_run = obs_all[run_global]
    road_run = road_all[run_global]
    cl_run = cl_all[run_global]

    print("Building corridor segments ...")
    seg_a, seg_b, seg_mask = build_segments_batch(cl_run)
    print(f"Evaluating {n_run} frames x 5 trajectories on GPU ...")
    t_eval = time.perf_counter()
    eval_out = evaluate_trajectories_batch(
        trajs=trajs,
        ego=ego_run,
        hitch0=hitch_run,
        obs=obs_run,
        road_bounds=road_run,
        seg_a=seg_a,
        seg_b=seg_b,
        seg_mask=seg_mask,
        params=params,
        lane_half_width=args.lane_half_width,
    )
    print(f"Evaluation done in {time.perf_counter() - t_eval:.1f}s")

    # Validate OT-MPC trailer_yaw vs independent RK4.
    rk4_diff = np.abs(
        np.asarray(eval_out["trailer_yaw"][:, [1, 3, 4]]) - ot_trailer_yaw
    ) * (180.0 / math.pi)
    rk4_diff = np.minimum(rk4_diff, 360.0 - rk4_diff)
    trailer_rk4_validation = {
        "max_abs_deg": float(np.max(rk4_diff)),
        "mean_abs_deg": float(np.mean(rk4_diff)),
        "p95_abs_deg": float(np.percentile(rk4_diff, 95)),
    }
    print("Trailer RK4 validation:", json.dumps(trailer_rk4_validation))

    # Validity masks on run frames.
    main_valid_run = main_valid_all[run_global]
    red_valid_run = red_valid_all[run_global]
    moving_run = moving_all[run_global]
    obs_dist_run = obs_dist_all[run_global]
    top10_ids = [d["slice_id"] for d in profile.get("top10_hard_slices", [])]
    top10_set = set(top10_ids)
    frame_slice_run = frame_slice_id[run_global]
    in_top10_run = np.isin(frame_slice_run, top10_ids)

    group_masks = {
        "Main": moving_run & main_valid_run,
        "Redundancy": moving_run & red_valid_run,
        "Common": moving_run & main_valid_run & red_valid_run,
    }
    group_desc = {
        "Main": "main_ilqr_valid & v>=1.5",
        "Redundancy": "red_ilqr_valid & v>=1.5",
        "Common": "main_ilqr_valid & red_ilqr_valid & v>=1.5",
    }
    group_planners = {
        "Main": ["iLQR-Main", "OT-MPC-Main"],
        "Redundancy": ["iLQR-Redundancy", "OT-MPC-Redundancy"],
        "Common": PLANNER_NAMES,
    }

    def _planner_meta(name: str):
        if name in OTMPC_META_INDICES:
            k = OTMPC_META_INDICES[name]
            return ot_mrm[:, k], ot_ms[:, k]
        return None, None

    def _agg(name: str, mask: np.ndarray) -> dict:
        if name in OTMPC_INDICES:
            k = OTMPC_INDICES[name]
            mk = OTMPC_META_INDICES[name]
            return aggregate_planner_metrics(
                eval_out, k, mask, ot_mrm[:, mk], ot_ms[:, mk],
            )
        k = ILQR_INDICES[name]
        valid = main_valid_run if name == "iLQR-Main" else red_valid_run
        return aggregate_planner_metrics(eval_out, k, mask & valid, None, None)

    groups_out = {}
    for gname in ("Main", "Redundancy", "Common"):
        gm = group_masks[gname]
        subsets = {}
        sub_masks = {
            "all_moving": gm,
            "close_obstacle": gm & (obs_dist_run <= 35.0),
            "top10_hard": gm & in_top10_run,
        }
        for skey, sm in sub_masks.items():
            planners = {}
            for pname in group_planners[gname]:
                planners[pname] = _agg(pname, sm)
            subsets[skey] = {
                "n_frames": int(np.sum(sm)),
                "planners": planners,
            }
        groups_out[gname] = {
            "description": group_desc[gname],
            "n_group_frames": int(np.sum(gm)),
            "subsets": subsets,
        }

    # Per-slice metrics (Main pair + Unified on main-valid moving frames in slice).
    global_to_run = np.full((n_total,), -1, dtype=np.int64)
    global_to_run[run_global] = np.arange(n_run, dtype=np.int64)
    slice_metrics: dict[str, dict] = {}
    for si, sid in enumerate(slice_ids):
        lo, hi = int(offsets[si]), int(offsets[si + 1])
        g_idx = np.arange(lo, hi)
        run_idx = global_to_run[g_idx]
        run_idx = run_idx[run_idx >= 0]
        if len(run_idx) == 0:
            slice_metrics[str(sid)] = {"n_frames": 0}
            continue
        sl_mask = np.zeros((n_run,), dtype=bool)
        sl_mask[run_idx] = True
        sl_mask &= moving_run & main_valid_run
        n_sl = int(np.sum(sl_mask))
        if n_sl == 0:
            slice_metrics[str(sid)] = {"n_frames": 0}
            continue
        il = _agg("iLQR-Main", sl_mask)
        ot = _agg("OT-MPC-Main", sl_mask)
        uni = _agg("OT-MPC-Unified", sl_mask)
        score = (
            100.0 * (il["coll_rate"] - ot["coll_rate"])
            + 100.0 * (il["trl_coll_rate"] - ot["trl_coll_rate"])
            + 10.0 * (ot["dac_ok_rate"] - il["dac_ok_rate"])
            + 0.5 * (ot["trl_gap_p10"] - il["trl_gap_p10"])
            + 0.5 * (ot["trc_gap_p10"] - il["trc_gap_p10"])
        )
        slice_metrics[str(sid)] = {
            "n_frames": n_sl,
            "iLQR-Main": il,
            "OT-MPC-Main": ot,
            "OT-MPC-Unified": uni,
            "improvement_score": float(score),
        }

    # Slice highlights.
    eligible = [
        (sid, sm) for sid, sm in slice_metrics.items()
        if sm.get("n_frames", 0) >= 10 and "iLQR-Main" in sm
    ]
    if len(eligible) < 5:
        eligible = [
            (sid, sm) for sid, sm in slice_metrics.items()
            if sm.get("n_frames", 0) >= 1 and "iLQR-Main" in sm
        ]
    top5_improve = [
        sid for sid, _ in sorted(
            eligible, key=lambda kv: kv[1]["improvement_score"], reverse=True,
        )[:5]
    ]

    def _bad_score(sm: dict) -> float:
        il = sm["iLQR-Main"]
        ot = sm["OT-MPC-Main"]
        mrm = ot.get("mrm_rate") or 0.0
        tight = max(0.0, 0.5 - ot["trl_gap_p10"])
        return -sm["improvement_score"] + 50.0 * mrm + 20.0 * tight

    top5_investigate = [
        sid for sid, _ in sorted(
            eligible, key=lambda kv: _bad_score(kv[1]), reverse=True,
        )[:5]
    ]
    # Keep Top-10 in profile order; drop missing ids.
    top10_present = [sid for sid in top10_ids if sid in slice_metrics]

    result = {
        "meta": {
            "base_cache": str(base_path),
            "ilqr_cache": str(ilqr_path),
            "records_dir": str(profile.get("records_dir", "")),
            "yaml": str(yaml_path),
            "lib_path": str(args.lib_path),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "data_summary": data_summary,
        "solver_config": {
            "n_particles": 12,
            "n_proposals": 128,
            "n_iterations": 4,
            "lane_half_width": args.lane_half_width,
            "filter_self_obs": True,
            "seed": args.seed,
            "variants": {
                "OT-MPC-Main": "Diffusion only (otmpc_main_gflags.conf)",
                "OT-MPC-Redundancy": "GuardModel only (otmpc_redundancy_gflags.conf)",
                "OT-MPC-Unified": "Diffusion + GuardModel unified",
            },
        },
        "trailer_rk4_validation": trailer_rk4_validation,
        "otmpc_runtime": {
            "total_run_frames": int(n_run),
            "elapsed_ms_mean": {
                name: float(np.mean(ot_ms[:, k]))
                for name, k in OTMPC_META_INDICES.items()
            },
            "elapsed_ms_p95": {
                name: float(np.percentile(ot_ms[:, k], 95))
                for name, k in OTMPC_META_INDICES.items()
            },
            "mrm_rate": {
                name: float(np.mean(ot_mrm[:, k] > 0))
                for name, k in OTMPC_META_INDICES.items()
            },
            "filtered_self_obstacles_mean": {
                name: float(np.mean(ot_filtered[:, k]))
                for name, k in OTMPC_META_INDICES.items()
            },
        },
        "groups": groups_out,
        "slice_metrics": slice_metrics,
        "slice_highlights": {
            "top10_hard": top10_present,
            "top5_improvement": top5_improve,
            "top5_investigate": top5_investigate,
        },
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(_json_safe(result), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {out_json}")

    md = render_markdown(result)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(f"Wrote {out_md}")

    # Console summary table for primary pairs.
    print("\n=== 72-MINUTE KPI COMPARISON (primary pairs) ===")
    for gname in ("Main", "Redundancy", "Common"):
        for skey in ("all_moving", "close_obstacle", "top10_hard"):
            sub = groups_out[gname]["subsets"][skey]
            print(f"\n[{gname} / {skey}] N={sub['n_frames']}")
            for pname, m in sub["planners"].items():
                if m.get("n_frames", 0) == 0:
                    continue
                print(
                    f"  {pname:<20} N={m['n_frames']:>5d} "
                    f"coll={100*m['coll_rate']:>5.2f}% trl_c={100*m['trl_coll_rate']:>5.2f}% "
                    f"dac={100*m['dac_ok_rate']:>5.2f}% trl_p10={m['trl_gap_p10']:>6.2f} "
                    f"hitch95={m['max_hitch_p95_deg']:>5.1f} alat95={m['max_alat_p95']:>5.2f} "
                    f"dk95={m['max_dkappa_p95']:>7.4f} prog={m['progress_4s_mean']:>5.2f} "
                    f"mrm={_fmt_pct(m.get('mrm_rate'))} ms={_fmt(m.get('elapsed_ms_mean'))}"
                )


if __name__ == "__main__":
    main()

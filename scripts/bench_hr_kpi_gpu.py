"""GPU parallel benchmark of GuardModel + MPPI vs OT-MPC on real HR ``robotruck`` KPI data.

Runs under ``/home/xfyai/miniforge3/envs/pred2plan_demo/bin/python`` (PyTorch 2.4+cu121
on RTX 3080 Ti) against ``/data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz``.
Measures exact GPU wall-clock latency (with ``torch.cuda.synchronize()``) alongside
full safety & comfort KPIs across multiple (M, K) configurations:

* ``M=128, K=4`` (exact parity with CPU-JAX baseline: 120 ms -> ? ms)
* ``M=128, K=2`` (fast warm-start config)
* ``M=512, K=4`` (4x higher parallel sample budget on GPU)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Allow running directly under host conda env without installing editable package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from etd.planning.truck_torch_gpu import (  # noqa: E402
    SCDConfigTorch,
    TruckGPUSolver,
    TruckParamsTorch,
    wrap_angle_torch,
)


def _filter_ego_self_obstacles_np(
    obs: np.ndarray,
    hitch_rad: float,
    params: TruckParamsTorch,
) -> np.ndarray:
    """Filter static/co-moving LiDAR OBBs interpenetrating ego 8-disc envelope at t=0."""
    yaw2 = -hitch_rad
    c2, s2 = math.cos(yaw2), math.sin(yaw2)
    discs = np.zeros((8, 2), dtype=np.float32)
    for i, x in enumerate(params.tractor_disc_x):
        discs[i] = (x, 0.0)
    hx = -params.hitch_offset
    for i, s in enumerate(params.trailer_disc_s):
        discs[3 + i] = (hx - s * c2, -s * s2)
    radii = np.array(
        [params.tractor_disc_radius] * 3 + [params.trailer_disc_radius] * 5,
        dtype=np.float32,
    )

    out = obs.copy()
    for k in range(len(out)):
        ox, oy, vx, vy, th, ol, ow = out[k]
        if ox > 500.0 or oy > 500.0:
            continue
        c, s = math.cos(float(th)), math.sin(float(th))
        dx = discs[:, 0] - float(ox)
        dy = discs[:, 1] - float(oy)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        qx = np.abs(lx) - 0.5 * max(float(ol), 0.3)
        qy = np.abs(ly) - 0.5 * max(float(ow), 0.3)
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        gap0 = float(np.min((outside + inside) - radii))
        if gap0 < 0.05 and math.hypot(float(vx), float(vy)) < 2.0:
            out[k, :2] = 1e4
            out[k, 2:4] = 0.0
    return out


@torch.no_grad()
def _eval_rollout_gpu(
    solver: TruckGPUSolver,
    start: torch.Tensor,
    knot: torch.Tensor,
    obs_pos: torch.Tensor,
    obs_vel: torch.Tensor,
    obs_yaw: torch.Tensor,
    obs_size: torch.Tensor,
    lane_y_min: float,
    lane_y_max: float,
    map_sdf: torch.Tensor | None,
) -> dict[str, float]:
    u = torch.clamp(solver.decode_knots(knot.unsqueeze(0)), -1.0, 1.0)  # (1, H, 2)
    traj = solver.rollout_batch(start, u)[0]  # (H, 7)
    pos, yaw1, vel, steer, yaw2 = traj[:, :2], traj[:, 2], traj[:, 3], traj[:, 5], traj[:, 6]
    discs = solver.footprint_centers(pos, yaw1, yaw2)  # (H, 8, 2)

    obs_traj = obs_pos.unsqueeze(0) + solver.t_horizon[:, None, None] * obs_vel.unsqueeze(0)
    diff = discs.unsqueeze(2) - obs_traj[:, None, :, :]  # (H, 8, K, 2)
    c_o = torch.cos(obs_yaw)[None, None, :]
    s_o = torch.sin(obs_yaw)[None, None, :]
    lx = diff[..., 0] * c_o + diff[..., 1] * s_o
    ly = -diff[..., 0] * s_o + diff[..., 1] * c_o
    qx = torch.abs(lx) - 0.5 * obs_size[None, None, :, 0]
    qy = torch.abs(ly) - 0.5 * obs_size[None, None, :, 1]
    outside = torch.hypot(torch.clamp(qx, min=0.0), torch.clamp(qy, min=0.0))
    inside = torch.clamp(torch.maximum(qx, qy), max=0.0)
    gaps = (outside + inside) - solver.disc_radii[None, :, None]

    trc_gap = float(gaps[:, :3, :].amin())
    trl_gap = float(gaps[:, 3:, :].amin())

    if map_sdf is not None:
        sdf_d = solver.sample_map_sdf(map_sdf, discs) - solver.disc_radii[None, :]
        min_road = float(sdf_d.amin())
    else:
        y_d = discs[..., 1]
        r_b = solver.disc_radii[None, :]
        min_road = float(torch.minimum(y_d - r_b - lane_y_min, lane_y_max - (y_d + r_b)).amin())

    max_hitch = float(torch.abs(wrap_angle_torch(yaw1 - yaw2)).amax() * (180.0 / math.pi))
    a_lat = torch.abs((vel * vel) / solver.params.tractor_wheelbase * torch.tan(steer))
    max_alat = float(a_lat.amax())
    progress = float(torch.hypot(pos[-1, 0] - start[0], pos[-1, 1] - start[1]))
    return {
        "coll": float(min(trc_gap, trl_gap) < 0.0),
        "trl_coll": float(trl_gap < 0.0),
        "dac_ok": float(min_road >= 0.0),
        "trc_gap": trc_gap,
        "trl_gap": trl_gap,
        "max_hitch": max_hitch,
        "max_alat": max_alat,
        "progress": progress,
    }


def run_suite(
    data: dict[str, np.ndarray],
    hard_only: bool,
    max_frames: int,
    stride: int,
    device: torch.device,
    compile_mode: str = "",
    use_triton: bool = False,
) -> None:
    ego_all = data["ego"]
    hitch_fused = data["trailer_hitch_fused"]
    guard_all = data["guard_traj"]
    obs_all = data["obstacles"]
    road_all = data["road_bounds"]
    cl_all = data["route_centerlines"]
    slice_ids = data["slice_ids"]
    slice_offsets = data["slice_offsets"]

    guard_ok = np.all(np.isfinite(guard_all), axis=(1, 2))
    obs_dist = np.min(np.linalg.norm(obs_all[:, :, :2], axis=-1), axis=1)
    mask = guard_ok & (ego_all[:, 3] >= 1.5) & (obs_dist <= 35.0)
    if hard_only:
        hard_set = {"20261214113000", "20261214112600", "20261214113500"}
        hm = np.zeros(len(ego_all), dtype=bool)
        for si, sid in enumerate(slice_ids):
            if str(sid) in hard_set:
                hm[int(slice_offsets[si]) : int(slice_offsets[si + 1])] = True
        mask = mask & hm
    sel_idx = np.flatnonzero(mask)[::stride][:max_frames]
    tag = "HARD CURVED SLICES" if hard_only else "ALL MOVING FRAMES"
    dev_name = torch.cuda.get_device_name(0)
    print(f"\n=== GPU BENCHMARK ({tag}, N={len(sel_idx)}, device={dev_name}) ===")

    params = TruckParamsTorch()
    configs = [
        ("GuardModel-Raw", None, None),
        ("MPPI-GPU(M=128)", "mppi", SCDConfigTorch(n_proposals=128, n_iterations=1)),
        ("OTMPC-GPU(128x2)", "otmpc", SCDConfigTorch(n_proposals=128, n_iterations=2)),
        ("OTMPC-GPU(128x4)", "otmpc", SCDConfigTorch(n_proposals=128, n_iterations=4)),
        ("OTMPC-GPU(512x4)", "otmpc", SCDConfigTorch(n_proposals=512, n_iterations=4)),
    ]

    # Pre-upload selected frame tensors to GPU so we measure pure planning + SDF latency
    frames_gpu = []
    for fi in sel_idx:
        v0 = float(ego_all[fi, 3])
        ax0 = float(np.clip(ego_all[fi, 4], params.a_min, params.a_max))
        h_rad = float(hitch_fused[fi])
        obs_c = _filter_ego_self_obstacles_np(obs_all[fi], h_rad, params)
        g_pts = guard_all[fi]
        cruise_v = max(float(np.nanmedian(g_pts[:, 3])), v0, 0.0)
        st_np = np.array([0.0, 0.0, 0.0, v0, ax0, 0.0, -h_rad], dtype=np.float32)
        frames_gpu.append((
            st_np,
            g_pts,
            torch.as_tensor(st_np, dtype=torch.float32, device=device),
            torch.as_tensor(g_pts, dtype=torch.float32, device=device),
            torch.as_tensor(obs_c[:, :2], dtype=torch.float32, device=device),
            torch.as_tensor(obs_c[:, 2:4], dtype=torch.float32, device=device),
            torch.as_tensor(obs_c[:, 4], dtype=torch.float32, device=device),
            torch.as_tensor(np.maximum(obs_c[:, 5:7], 0.3), dtype=torch.float32, device=device),
            torch.as_tensor(cl_all[fi], dtype=torch.float32, device=device),
            cruise_v,
            float(road_all[fi, 0]),
            float(road_all[fi, 1]),
        ))

    header = (
        f"{'planner':<18} {'N':>4} {'coll%':>6} {'trl_c%':>7} {'dac%':>6} "
        f"{'trc_p10':>8} {'trl_p10':>8} {'alat':>6} {'prog_m':>7} {'mrm':>4} "
        f"{'mean_ms':>8} {'p95_ms':>7}"
    )
    print(header)
    print("-" * len(header))

    for name, mode, cfg in configs:
        solver = TruckGPUSolver(
            params=params, cfg=cfg or SCDConfigTorch(), device=device, use_triton=use_triton,
        )
        if compile_mode:
            solver.compile_kernels(mode=compile_mode)
        gen = torch.Generator(device=device)
        gen.manual_seed(0)

        # Warmup 5 frames on GPU
        for wf in frames_gpu[:5]:
            st_np, gp_np, st, gp, op, ov, oy, osz, cl, cv, ymin, ymax = wf
            sdf = solver.build_corridor_sdf_gpu(cl)
            gk, pr, mrm_k = solver.make_priors_hybrid_cpu_to_gpu(st_np, gp_np, cv, ymin, ymax)
            if mode == "otmpc":
                solver.plan_otmpc(st, pr, mrm_k, op, ov, oy, osz, cv, ymin, ymax, sdf, gen)
            elif mode == "mppi":
                solver.plan_mppi(st, pr, mrm_k, op, ov, oy, osz, cv, ymin, ymax, sdf, gen)
        torch.cuda.synchronize()

        rows = []
        times_ms = []
        mrm_cnt = 0
        for fr in frames_gpu:
            st_np, gp_np, st, gp, op, ov, oy, osz, cl, cv, ymin, ymax = fr
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sdf = solver.build_corridor_sdf_gpu(cl)
            gk, pr, mrm_k = solver.make_priors_hybrid_cpu_to_gpu(st_np, gp_np, cv, ymin, ymax)
            if mode is None:
                chosen, mrm = gk[0], False
            elif mode == "mppi":
                chosen, mrm = solver.plan_mppi(
                    st, pr, mrm_k, op, ov, oy, osz, cv, ymin, ymax, sdf, gen,
                )
            else:
                chosen, mrm = solver.plan_otmpc(
                    st, pr, mrm_k, op, ov, oy, osz, cv, ymin, ymax, sdf, gen,
                )
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1e3)
            mrm_cnt += int(mrm)
            rows.append(_eval_rollout_gpu(solver, st, chosen, op, ov, oy, osz, ymin, ymax, sdf))

        n = len(rows)
        coll_pct = 100.0 * sum(r["coll"] for r in rows) / n
        trl_c_pct = 100.0 * sum(r["trl_coll"] for r in rows) / n
        dac_pct = 100.0 * sum(r["dac_ok"] for r in rows) / n
        trc_p10 = float(np.percentile([r["trc_gap"] for r in rows], 10))
        trl_p10 = float(np.percentile([r["trl_gap"] for r in rows], 10))
        alat = float(np.percentile([r["max_alat"] for r in rows], 95))
        prog = float(np.mean([r["progress"] for r in rows]))
        mean_ms = float(np.mean(times_ms))
        p95_ms = float(np.percentile(times_ms, 95))
        print(
            f"{name:<18} {n:>4} {coll_pct:>5.1f}% {trl_c_pct:>6.1f}% {dac_pct:>5.1f}% "
            f"{trc_p10:>8.2f} {trl_p10:>8.2f} {alat:>6.2f} {prog:>7.1f} {mrm_cnt:>4} "
            f"{mean_ms:>8.2f} {p95_ms:>7.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        default="/data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz",
    )
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument(
        "--compile",
        default="",
        help="Optional torch.compile mode (e.g. 'default', 'reduce-overhead')",
    )
    parser.add_argument(
        "--triton",
        action="store_true",
        help="Use fused single-kernel Triton GPU rollout+OBB+SDF evaluator",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available in this Python environment")
    device = torch.device("cuda:0")
    data = dict(np.load(args.cache, allow_pickle=False))

    run_suite(
        data, hard_only=False, max_frames=args.max_frames, stride=10,
        device=device, compile_mode=args.compile, use_triton=args.triton,
    )
    run_suite(
        data, hard_only=True, max_frames=args.max_frames, stride=5,
        device=device, compile_mode=args.compile, use_triton=args.triton,
    )


if __name__ == "__main__":
    main()

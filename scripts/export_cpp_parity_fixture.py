"""Export golden real HR KPI frames + Python GPU reference costs for C++ parity test."""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from etd.planning.truck_torch_gpu import (  # noqa: E402
    SCDConfigTorch,
    TruckGPUSolver,
    TruckParamsTorch,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", default="/data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz",
    )
    parser.add_argument("--out", default="results/cpp_parity_golden.bin")
    parser.add_argument("--n-frames", type=int, default=8)
    parser.add_argument("--batch-m", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data = np.load(args.cache, allow_pickle=False)
    ego_all = data["ego"]
    hitch_fused = data["trailer_hitch_fused"]
    guard_all = data["guard_traj"]
    obs_all = data["obstacles"]
    road_all = data["road_bounds"]
    cl_all = data["route_centerlines"]

    guard_ok = np.all(np.isfinite(guard_all), axis=(1, 2))
    obs_dist = np.min(np.linalg.norm(obs_all[:, :, :2], axis=-1), axis=1)
    cand = np.flatnonzero(guard_ok & (ego_all[:, 3] >= 2.0) & (obs_dist <= 30.0))
    sel = cand[::25][: args.n_frames]

    params = TruckParamsTorch()
    cfg = SCDConfigTorch(n_proposals=args.batch_m)
    solver = TruckGPUSolver(params=params, cfg=cfg, device=device)
    rng = np.random.default_rng(42)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        n_obs = obs_all.shape[1]
        n_priors = 6
        n_knots = cfg.n_knots
        f.write(struct.pack("<5i", len(sel), args.batch_m, n_obs, n_priors, n_knots))

        for fi in sel:
            v0 = float(ego_all[fi, 3])
            ax0 = float(np.clip(ego_all[fi, 4], params.a_min, params.a_max))
            h_rad = float(hitch_fused[fi])
            ego_np = np.array([0.0, 0.0, 0.0, v0, ax0, 0.0, -h_rad], dtype=np.float32)
            g_pts = guard_all[fi]
            cruise_v = max(float(np.nanmedian(g_pts[:, 3])), v0, 0.0)
            y_min, y_max = float(road_all[fi, 0]), float(road_all[fi, 1])

            obs = obs_all[fi].copy().astype(np.float32)
            obs[:, 5:7] = np.maximum(obs[:, 5:7], 0.3)

            # Gather valid centerline segments
            segs = []
            for lane in cl_all[fi]:
                for j in range(len(lane) - 1):
                    p0, p1 = lane[j], lane[j + 1]
                    if np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)):
                        segs.append((float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
            segs_np = np.asarray(segs, dtype=np.float32) if segs else np.zeros((0, 4), np.float32)

            _, priors_gpu, _ = solver.make_priors_hybrid_cpu_to_gpu(
                ego_np, g_pts, cruise_v, y_min, y_max,
            )
            knots_np = rng.uniform(-0.8, 0.8, size=(args.batch_m, 2 * n_knots)).astype(np.float32)
            knots_gpu = torch.as_tensor(knots_np, device=device)

            st_gpu = torch.as_tensor(ego_np, device=device)
            cl_gpu = torch.as_tensor(cl_all[fi], dtype=torch.float32, device=device)
            sdf_gpu = solver.build_corridor_sdf_gpu(cl_gpu)
            costs_gpu, safe_gpu = solver.evaluate_knots(
                st_gpu,
                knots_gpu,
                torch.as_tensor(obs[:, :2], device=device),
                torch.as_tensor(obs[:, 2:4], device=device),
                torch.as_tensor(obs[:, 4], device=device),
                torch.as_tensor(obs[:, 5:7], device=device),
                cruise_v,
                y_min,
                y_max,
                sdf_gpu,
                priors_gpu,
            )

            f.write(ego_np.tobytes())
            f.write(struct.pack("<3f", cruise_v, y_min, y_max))
            f.write(obs.tobytes())
            f.write(struct.pack("<i", len(segs_np)))
            if len(segs_np) > 0:
                f.write(segs_np.tobytes())
            f.write(priors_gpu.cpu().numpy().astype(np.float32).tobytes())
            f.write(knots_np.tobytes())
            f.write(costs_gpu.cpu().numpy().astype(np.float32).tobytes())
            f.write(safe_gpu.cpu().numpy().astype(np.uint8).tobytes())

    print(f"Wrote golden parity fixture: {out_path} ({len(sel)} frames x {args.batch_m} knots)")


if __name__ == "__main__":
    main()

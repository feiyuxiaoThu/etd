"""Extract timestamp-aligned real-vehicle iLQR and one-stage Diffusion trajectories.

Reads the frozen 10 Hz KPI route cache (``truck_20261214_kpi_cache.npz``) for
the authoritative slice list, 10 Hz timestamps and ego ENU poses, then scans the
three planning topics in every ``ad.record`` slice:

* ``/hirain/planning/main_trajectory``       (ENU ADCTrajectory, main iLQR)
* ``/hirain/planning/redundency_trajectory`` (ENU ADCTrajectory, redundancy iLQR)
* ``/hirain/planner/trajectories``           (base_link PlannerModelResult, one-stage Diffusion)

Outputs a companion cache (never modifies the frozen base cache):

* ``main_ilqr_traj (N, 40, 5)``  ``[x, y, yaw, v, kappa]`` in base_link at
  ``t = 0.1, 0.2, ..., 4.0 s``
* ``main_ilqr_valid (N,)``, ``main_ilqr_t_end (N,)``
* ``red_ilqr_traj (N, 40, 5)``, ``red_ilqr_valid (N,)``, ``red_ilqr_t_end (N,)``
* ``diff_traj (N, 4, 8, 4)`` ``[x, y, theta, v]`` in base_link at
  ``t = 0.5, 1.0, ..., 4.0 s`` (selected mode reordered to index 0)
* ``diff_n_modes (N,)``, ``diff_valid (N,)``, ``diff_selected (N,)``

Usage::

    /home/xfyai/miniforge3/envs/pred2plan_demo/bin/python scripts/extract_hr_kpi_ilqr.py \
        --records-dir /data/datasets/AD_Datasets/HR/truck_20261214 \
        --base-cache /data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz \
        --out /data/datasets/AD_Datasets/HR/truck_20261214_ilqr_cache.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

TARGET_TIMES = np.arange(1, 41, dtype=np.float64) * 0.1
GUARD_REL_TIMES = np.arange(1, 9, dtype=np.float64) * 0.5
MAX_ALIGN_DT_S = 0.5
N_TARGET = 40
N_DIFF_MODES = 4
N_DIFF_PTS = 8

PLANNING_TOPICS = (
    "/hirain/planning/main_trajectory",
    "/hirain/planning/redundency_trajectory",
    "/hirain/planner/trajectories",
)


def wrap_angle(angle):
    """Wrap angle(s) into ``(-pi, pi]``."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def enu_to_base_link(
    x_enu: np.ndarray,
    y_enu: np.ndarray,
    theta_enu: np.ndarray,
    ego_xyyaw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform ENU ``(x, y, theta)`` arrays into the ego ``base_link`` frame.

    ``ego_xyyaw`` is ``[x_enu, y_enu, yaw_enu]``.  ``base_link`` x points
    forward along the tractor heading, y points left.
    """
    ex, ey, eyaw = float(ego_xyyaw[0]), float(ego_xyyaw[1]), float(ego_xyyaw[2])
    dx = np.asarray(x_enu, dtype=np.float64) - ex
    dy = np.asarray(y_enu, dtype=np.float64) - ey
    c, s = math.cos(eyaw), math.sin(eyaw)
    xb = c * dx + s * dy
    yb = -s * dx + c * dy
    yawb = wrap_angle(np.asarray(theta_enu, dtype=np.float64) - eyaw)
    return xb, yb, yawb


def resample_trajectory(
    t_src: np.ndarray,
    pts_src: np.ndarray,
    target_t: np.ndarray = TARGET_TIMES,
    anchor: np.ndarray | None = None,
    t_end_required: float = 4.0,
) -> np.ndarray | None:
    """Linearly resample ``(M, 5) [x, y, yaw, v, kappa]`` onto ``target_t``.

    Yaw is unwrapped before interpolation and wrapped back afterwards.  If
    ``anchor`` is supplied (5,), it is prepended at ``t = 0``.  Returns
    ``(len(target_t), 5)`` float32 or ``None`` when the source trajectory is
    invalid / does not cover ``t_end_required``.
    """
    t = np.asarray(t_src, dtype=np.float64).reshape(-1)
    pts = np.asarray(pts_src, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 5 or len(t) < 2:
        return None
    if len(t) != len(pts) or not np.all(np.isfinite(t)):
        return None
    if not np.all(np.isfinite(pts)):
        return None
    order = np.argsort(t, kind="stable")
    t = t[order]
    pts = pts[order]
    # Drop duplicate timestamps (keep first).
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t = t[keep]
    pts = pts[keep]
    if len(t) < 2:
        return None
    if anchor is not None:
        anchor = np.asarray(anchor, dtype=np.float64).reshape(1, 5)
        if not np.all(np.isfinite(anchor)):
            return None
        if t[0] > 1e-6:
            t = np.concatenate([[0.0], t])
            pts = np.concatenate([anchor, pts], axis=0)
    if float(t[-1]) < float(t_end_required) - 1e-6:
        return None
    if float(t[0]) > float(target_t[0]) + 1e-6:
        return None

    yaw_unwrapped = np.unwrap(pts[:, 2])
    out = np.empty((len(target_t), 5), dtype=np.float64)
    out[:, 0] = np.interp(target_t, t, pts[:, 0])
    out[:, 1] = np.interp(target_t, t, pts[:, 1])
    out[:, 2] = np.interp(target_t, t, yaw_unwrapped)
    out[:, 3] = np.interp(target_t, t, pts[:, 3])
    out[:, 4] = np.interp(target_t, t, pts[:, 4])
    out[:, 2] = wrap_angle(out[:, 2])
    if not np.all(np.isfinite(out)):
        return None
    return out.astype(np.float32)


def parse_adc_trajectory(msg) -> tuple[np.ndarray, np.ndarray, float]:
    """Parse an ``ADCTrajectory`` into ``(t_rel, pts_enu (M, 5), t_end)``."""
    raw = getattr(msg, "trajectory_point", None) or []
    rows: list[tuple[float, float, float, float, float, float]] = []
    for tp in raw:
        pp = getattr(tp, "path_point", None)
        if pp is None:
            continue
        t_rel = float(getattr(tp, "relative_time", 0.0))
        x = float(getattr(pp, "x", 0.0))
        y = float(getattr(pp, "y", 0.0))
        theta = float(getattr(pp, "theta", 0.0))
        v = float(getattr(tp, "v", 0.0))
        kappa = float(getattr(pp, "kappa", 0.0))
        rows.append((t_rel, x, y, theta, v, kappa))
    if not rows:
        return np.zeros((0,), dtype=np.float64), np.zeros((0, 5), dtype=np.float64), float("nan")
    arr = np.asarray(rows, dtype=np.float64)
    t_rel = arr[:, 0]
    pts = arr[:, 1:]
    return t_rel, pts, float(np.max(t_rel))


def extract_diff_message(
    msg,
    max_modes: int = N_DIFF_MODES,
    n_pts: int = N_DIFF_PTS,
) -> tuple[np.ndarray, int, int, bool]:
    """Parse one-stage Diffusion ``PlannerModelResult`` in base_link.

    Returns ``(traj (max_modes, n_pts, 4) [x,y,theta,v], n_modes, selected, valid)``.
    The ``selected_mode`` trajectory is placed at index 0 when valid.
    """
    traj = np.full((max_modes, n_pts, 4), np.nan, dtype=np.float32)
    trajs = getattr(msg, "trajectories", None) or []
    if not trajs:
        return traj, 0, -1, False
    n_raw = len(trajs)
    sel = int(getattr(msg, "selected_mode", 0))
    if sel < 0 or sel >= n_raw:
        sel = 0
    order = [sel] + [i for i in range(n_raw) if i != sel]

    valid_modes: list[np.ndarray] = []
    for mi in order:
        if len(valid_modes) >= max_modes:
            break
        pts = getattr(trajs[mi], "points", None) or []
        if len(pts) < n_pts:
            continue
        mode = np.full((n_pts, 4), np.nan, dtype=np.float32)
        ok = True
        for j in range(n_pts):
            p = pts[j]
            pt = getattr(p, "point", p)
            vals = (
                float(getattr(pt, "x", np.nan)),
                float(getattr(pt, "y", np.nan)),
                float(getattr(pt, "theta", np.nan)),
                float(getattr(p, "v", np.nan)),
            )
            if not all(math.isfinite(v) for v in vals):
                ok = False
                break
            mode[j] = vals
        if ok:
            valid_modes.append(mode)
    if not valid_modes:
        return traj, 0, sel, False
    for k, mode in enumerate(valid_modes):
        traj[k] = mode
    return traj, len(valid_modes), sel, True


def align_nearest(
    src_times: np.ndarray,
    target_times: np.ndarray,
    max_dt: float = MAX_ALIGN_DT_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbour alignment with a max timestamp difference gate."""
    src = np.asarray(src_times, dtype=np.float64)
    tgt = np.asarray(target_times, dtype=np.float64)
    if len(src) == 0:
        return np.zeros((len(tgt),), dtype=np.int64), np.zeros((len(tgt),), dtype=bool)
    idx = np.searchsorted(src, tgt)
    idx = np.clip(idx, 0, len(src) - 1)
    prev = np.clip(idx - 1, 0, len(src) - 1)
    choose_prev = np.abs(src[prev] - tgt) < np.abs(src[idx] - tgt)
    best = np.where(choose_prev, prev, idx)
    valid = np.abs(src[best] - tgt) <= max_dt
    return best, valid


def _extract_adc_topic(
    aligned_idx: np.ndarray,
    aligned_valid: np.ndarray,
    parsed: list[tuple[np.ndarray, np.ndarray, float]],
    ego_slice: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform + resample one aligned ENU ADCTrajectory topic for a slice."""
    n = len(aligned_idx)
    traj = np.full((n, N_TARGET, 5), np.nan, dtype=np.float32)
    valid = np.zeros((n,), dtype=bool)
    t_end = np.full((n,), np.nan, dtype=np.float32)
    for fi in range(n):
        if not aligned_valid[fi]:
            continue
        t_rel, pts_enu, te = parsed[int(aligned_idx[fi])]
        t_end[fi] = te
        if len(t_rel) < 2 or not math.isfinite(te) or te < 4.0 - 1e-6:
            continue
        ego = ego_slice[fi]
        xb, yb, yawb = enu_to_base_link(
            pts_enu[:, 0], pts_enu[:, 1], pts_enu[:, 2], ego[:3],
        )
        pts_base = np.stack([xb, yb, yawb, pts_enu[:, 3], pts_enu[:, 4]], axis=-1)
        anchor = np.array([0.0, 0.0, 0.0, float(ego[3]), 0.0], dtype=np.float64)
        out = resample_trajectory(t_rel, pts_base, TARGET_TIMES, anchor=anchor)
        if out is None:
            continue
        traj[fi] = out
        valid[fi] = True
    return traj, valid, t_end


def extract_slice(task: dict) -> dict:
    """Worker: read one record slice and return aligned compact arrays."""
    from cyber_record.record import Record

    rec_path = Path(task["rec_path"])
    slice_id = task["slice_id"]
    slice_ts = np.asarray(task["timestamps"], dtype=np.float64)
    slice_ego = np.asarray(task["ego"], dtype=np.float32)
    n = len(slice_ts)

    main_times: list[float] = []
    main_parsed: list[tuple[np.ndarray, np.ndarray, float]] = []
    red_times: list[float] = []
    red_parsed: list[tuple[np.ndarray, np.ndarray, float]] = []
    diff_times: list[float] = []
    diff_parsed: list[tuple[np.ndarray, int, int, bool]] = []

    rec = Record(str(rec_path))
    try:
        for topic, msg, t_ns in rec.read_messages(topics=list(PLANNING_TOPICS)):
            ts = float(t_ns) * 1e-9
            if topic == "/hirain/planning/main_trajectory":
                main_times.append(ts)
                main_parsed.append(parse_adc_trajectory(msg))
            elif topic == "/hirain/planning/redundency_trajectory":
                red_times.append(ts)
                red_parsed.append(parse_adc_trajectory(msg))
            elif topic == "/hirain/planner/trajectories":
                diff_times.append(ts)
                diff_parsed.append(extract_diff_message(msg))
    finally:
        close = getattr(rec, "close", None)
        if callable(close):
            close()

    # --- Main iLQR ---
    m_idx, m_valid = align_nearest(np.asarray(main_times), slice_ts)
    main_traj, main_valid, main_t_end = _extract_adc_topic(
        m_idx, m_valid, main_parsed, slice_ego,
    )

    # --- Redundancy iLQR ---
    r_idx, r_valid = align_nearest(np.asarray(red_times), slice_ts)
    red_traj, red_valid, red_t_end = _extract_adc_topic(
        r_idx, r_valid, red_parsed, slice_ego,
    )

    # --- One-stage Diffusion ---
    d_idx, d_aligned = align_nearest(np.asarray(diff_times), slice_ts)
    diff_traj = np.full((n, N_DIFF_MODES, N_DIFF_PTS, 4), np.nan, dtype=np.float32)
    diff_n_modes = np.zeros((n,), dtype=np.int32)
    diff_valid = np.zeros((n,), dtype=bool)
    diff_selected = np.full((n,), -1, dtype=np.int32)
    for fi in range(n):
        if not d_aligned[fi]:
            continue
        traj, n_modes, sel, ok = diff_parsed[int(d_idx[fi])]
        diff_selected[fi] = sel
        if not ok:
            continue
        diff_traj[fi] = traj
        diff_n_modes[fi] = n_modes
        diff_valid[fi] = True

    return {
        "slice_id": slice_id,
        "main_ilqr_traj": main_traj,
        "main_ilqr_valid": main_valid,
        "main_ilqr_t_end": main_t_end,
        "red_ilqr_traj": red_traj,
        "red_ilqr_valid": red_valid,
        "red_ilqr_t_end": red_t_end,
        "diff_traj": diff_traj,
        "diff_n_modes": diff_n_modes,
        "diff_valid": diff_valid,
        "diff_selected": diff_selected,
    }


def _coord_self_check(traj: np.ndarray, valid: np.ndarray, name: str) -> dict:
    if not np.any(valid):
        return {"name": name, "valid_frames": 0}
    first = traj[valid, 0, :2]
    dist = np.linalg.norm(first.astype(np.float64), axis=-1)
    return {
        "name": name,
        "valid_frames": int(np.sum(valid)),
        "first_point_dist_p50_m": round(float(np.percentile(dist, 50)), 4),
        "first_point_dist_p95_m": round(float(np.percentile(dist, 95)), 4),
        "first_point_dist_max_m": round(float(np.max(dist)), 4),
        "first_point_gt_2m_frames": int(np.sum(dist > 2.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records-dir", default="/data/datasets/AD_Datasets/HR/truck_20261214",
    )
    parser.add_argument(
        "--base-cache", default="/data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz",
    )
    parser.add_argument(
        "--out", default="/data/datasets/AD_Datasets/HR/truck_20261214_ilqr_cache.npz",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--max-slices", type=int, default=0, help="0 = all slices")
    args = parser.parse_args()

    base = np.load(args.base_cache, allow_pickle=False)
    slice_ids = np.asarray(base["slice_ids"])
    offsets = np.asarray(base["slice_offsets"], dtype=np.int64)
    timestamps = np.asarray(base["timestamps"], dtype=np.float64)
    ego = np.asarray(base["ego"], dtype=np.float32)
    if len(offsets) != len(slice_ids) + 1 or int(offsets[-1]) != len(timestamps):
        raise ValueError("Inconsistent base cache slice_offsets / timestamps")
    if ego.shape != (len(timestamps), 5):
        raise ValueError(f"Unexpected ego shape {ego.shape}")

    root = Path(args.records_dir)
    n_slices = len(slice_ids) if args.max_slices <= 0 else min(args.max_slices, len(slice_ids))
    tasks: list[dict] = []
    for si in range(n_slices):
        sid = str(slice_ids[si])
        rec_path = root / sid / "ad.record"
        if not rec_path.exists():
            raise FileNotFoundError(rec_path)
        lo, hi = int(offsets[si]), int(offsets[si + 1])
        tasks.append({
            "slice_id": sid,
            "rec_path": str(rec_path),
            "timestamps": timestamps[lo:hi],
            "ego": ego[lo:hi],
        })

    print(f"Extracting {len(tasks)} slices from {root} with {args.workers} workers ...")
    t0 = time.perf_counter()
    results: list[dict | None] = [None] * len(tasks)
    if args.workers <= 1:
        for i, task in enumerate(tasks):
            results[i] = extract_slice(task)
            if (i + 1) % 8 == 0 or (i + 1) == len(tasks):
                print(f"  [{i + 1}/{len(tasks)}] elapsed={time.perf_counter() - t0:.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            fut_to_i = {pool.submit(extract_slice, task): i for i, task in enumerate(tasks)}
            done = 0
            for fut in as_completed(fut_to_i):
                i = fut_to_i[fut]
                results[i] = fut.result()
                done += 1
                if done % 8 == 0 or done == len(tasks):
                    print(f"  [{done}/{len(tasks)}] elapsed={time.perf_counter() - t0:.1f}s")

    # Concatenate in canonical slice order.
    all_res = [r for r in results if r is not None]
    if len(all_res) != len(tasks):
        raise RuntimeError("Some slices failed to extract")

    def cat(key: str) -> np.ndarray:
        return np.concatenate([r[key] for r in all_res], axis=0)

    main_traj = cat("main_ilqr_traj")
    main_valid = cat("main_ilqr_valid")
    main_t_end = cat("main_ilqr_t_end")
    red_traj = cat("red_ilqr_traj")
    red_valid = cat("red_ilqr_valid")
    red_t_end = cat("red_ilqr_t_end")
    diff_traj = cat("diff_traj")
    diff_n_modes = cat("diff_n_modes")
    diff_valid = cat("diff_valid")
    diff_selected = cat("diff_selected")
    n_total = len(timestamps[: int(offsets[n_slices])])

    if len(main_traj) != n_total or len(diff_traj) != n_total:
        raise RuntimeError(f"Frame count mismatch: expected {n_total}, got {len(main_traj)}")

    # Guard against silently saving NaNs inside valid trajectories.
    if np.any(main_valid) and not np.all(np.isfinite(main_traj[main_valid])):
        raise RuntimeError("Non-finite values inside valid main_ilqr_traj")
    if np.any(red_valid) and not np.all(np.isfinite(red_traj[red_valid])):
        raise RuntimeError("Non-finite values inside valid red_ilqr_traj")
    if np.any(diff_valid):
        for fi in np.flatnonzero(diff_valid):
            nm = int(diff_n_modes[fi])
            if nm <= 0 or not np.all(np.isfinite(diff_traj[fi, :nm])):
                raise RuntimeError(f"Non-finite values inside valid diff_traj at frame {fi}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        slice_ids=slice_ids[:n_slices],
        slice_offsets=offsets[: n_slices + 1],
        timestamps=timestamps[:n_total],
        main_ilqr_traj=main_traj,
        main_ilqr_valid=main_valid,
        main_ilqr_t_end=main_t_end,
        red_ilqr_traj=red_traj,
        red_ilqr_valid=red_valid,
        red_ilqr_t_end=red_t_end,
        diff_traj=diff_traj,
        diff_n_modes=diff_n_modes,
        diff_valid=diff_valid,
        diff_selected=diff_selected,
    )

    main_check = _coord_self_check(main_traj, main_valid, "main_ilqr")
    red_check = _coord_self_check(red_traj, red_valid, "red_ilqr")
    moving = ego[:n_total, 3] >= 1.5
    summary = {
        "records_dir": str(root),
        "base_cache": str(args.base_cache),
        "out": str(out_path),
        "cache_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "num_slices": n_slices,
        "total_frames": n_total,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "coverage": {
            "main_ilqr_valid": int(np.sum(main_valid)),
            "main_ilqr_valid_ratio": round(float(np.mean(main_valid)), 4),
            "main_ilqr_valid_moving": int(np.sum(main_valid & moving)),
            "red_ilqr_valid": int(np.sum(red_valid)),
            "red_ilqr_valid_ratio": round(float(np.mean(red_valid)), 4),
            "red_ilqr_valid_moving": int(np.sum(red_valid & moving)),
            "diff_valid": int(np.sum(diff_valid)),
            "diff_valid_ratio": round(float(np.mean(diff_valid)), 4),
            "diff_valid_moving": int(np.sum(diff_valid & moving)),
            "common_main_red_valid": int(np.sum(main_valid & red_valid)),
            "common_main_red_moving": int(np.sum(main_valid & red_valid & moving)),
        },
        "coordinate_self_check": {
            "main_ilqr": main_check,
            "red_ilqr": red_check,
            "note": "First point must sit near ego rear axle (<2 m); reverse rotation would give hundreds of metres.",
        },
        "diff_n_modes_mean_valid": round(float(np.mean(diff_n_modes[diff_valid])), 3) if np.any(diff_valid) else 0.0,
    }
    print("\n=== EXTRACTION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

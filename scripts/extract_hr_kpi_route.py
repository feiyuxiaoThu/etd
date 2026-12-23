"""Extract aligned 10 Hz KPI route cache from HR ``truck_20261214`` ``ad.record`` files.

Runs under the host ``pred2plan_demo`` conda environment (which has
``cyber_record`` installed), parses all 1-minute ``ad.record`` slices under
``--records-dir``, aligns at 10 Hz:

* Ego pose, speed, heading, accel (``/hirain/localization/global_pose``)
* Real LiDAR trailer hitch angle (``/hirain/perception/lidar_trailer_angle``)
* Real onboard FlowDrive GuardModel trajectories (``/hirain/flowdrive/planner/trajectories``)
* Real onboard tracked obstacles in base_link OBBs (``/hirain/perception/lidar_tracking_obstacles``)
* Road-edge y-bounds in base_link (``/hirain/perception/corrected_route_line``)

Also validates the ``robotruck`` RK4 trailer heading ODE (``L2=8.095 m``,
``hitch_offset=-0.326 m``) directly against the recorded LiDAR trailer angle
and identifies high-value hard-case slices (curves, high hitch, close OBBs).

Usage::

    /home/xfyai/miniforge3/envs/pred2plan_demo/bin/python scripts/extract_hr_kpi_route.py \
        --records-dir /data/datasets/AD_Datasets/HR/truck_20261214 \
        --out /data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from cyber_record.record import Record

# Exact robotruck trailer parameters from vehicle_param.yaml
TRAILER_WHEELBASE_M = 8.095
HITCH_OFFSET_M = -0.326  # negative = 0.326 m ahead of tractor rear axle

CHANNELS = {
    "/hirain/localization/global_pose",
    "/hirain/perception/lidar_trailer_angle",
    "/hirain/flowdrive/planner/trajectories",
    "/hirain/perception/lidar_tracking_obstacles",
    "/hirain/perception/corrected_route_line",
}


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _step_trailer_rk4(
    yaw1_start: float,
    yaw1_end: float,
    yaw2: float,
    v_avg: float,
    dt: float,
) -> float:
    if dt <= 1e-6:
        return _wrap(yaw2)
    dth1 = _wrap(yaw1_end - yaw1_start)
    w1 = dth1 / dt

    def deriv(tau: float, th2: float) -> float:
        h = (yaw1_start + tau * dth1) - th2
        return (v_avg / TRAILER_WHEELBASE_M) * math.sin(h) - (
            HITCH_OFFSET_M / TRAILER_WHEELBASE_M
        ) * w1 * math.cos(h)

    k1 = deriv(0.0, yaw2)
    k2 = deriv(0.5, yaw2 + 0.5 * dt * k1)
    k3 = deriv(0.5, yaw2 + 0.5 * dt * k2)
    k4 = deriv(1.0, yaw2 + dt * k3)
    return _wrap(yaw2 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))


def _extract_yaw_from_pose(msg) -> float:
    """Extract unambiguous ENU yaw in radians from ``orientation`` quaternion first."""
    ori = getattr(msg, "orientation", None)
    if ori is not None:
        qx = float(getattr(ori, "qx", 0.0))
        qy = float(getattr(ori, "qy", 0.0))
        qz = float(getattr(ori, "qz", 0.0))
        qw = float(getattr(ori, "qw", 0.0))
        if qx * qx + qy * qy + qz * qz + qw * qw > 1e-6:
            return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    h = float(getattr(msg, "heading", 0.0))
    if abs(h) > 2.0 * math.pi:
        h = math.radians(h)
    return _wrap(h)


def _extract_guard_traj(msg, n_pts: int = 8) -> np.ndarray:
    """Extract selected FlowDrive trajectory (8, 4) [x, y, theta, v] in base_link."""
    out = np.full((n_pts, 4), np.nan, dtype=np.float32)
    trajs = getattr(msg, "trajectories", None)
    if not trajs:
        return out
    sel = int(getattr(msg, "selected_mode", 0))
    if sel < 0 or sel >= len(trajs):
        sel = 0
    traj = trajs[sel]
    pts = (
        getattr(traj, "trajectory_point", None)
        or getattr(traj, "points", None)
        or getattr(traj, "path_point", None)
        or []
    )
    if not pts:
        # Fallback: inspect first repeated field on Trajectory
        for field_desc, val in traj.ListFields():
            if field_desc.label == field_desc.LABEL_REPEATED and len(val) > 0:
                pts = val
                break
    for i in range(min(n_pts, len(pts))):
        p = pts[i]
        pp = getattr(p, "path_point", p)
        out[i, 0] = float(getattr(pp, "x", getattr(p, "x", 0.0)))
        out[i, 1] = float(getattr(pp, "y", getattr(p, "y", 0.0)))
        out[i, 2] = float(getattr(pp, "theta", getattr(p, "theta", 0.0)))
        out[i, 3] = float(getattr(p, "v", getattr(pp, "v", 0.0)))
    return out


def _extract_obstacles_local(msg, max_obs: int = 16) -> np.ndarray:
    """Extract closest ``max_obs`` obstacles (16, 7) [x, y, vx, vy, theta, L, W] in base_link."""
    out = np.zeros((max_obs, 7), dtype=np.float32)
    out[:, :2] = 1e4
    raw_obs = getattr(msg, "perception_obstacles", None) or []
    if not raw_obs:
        return out

    cands = []
    for o in raw_obs:
        pos = getattr(o, "position", None)
        if pos is None:
            continue
        x = float(getattr(pos, "x", 1e4))
        y = float(getattr(pos, "y", 1e4))
        d = math.hypot(x, y)
        if d > 85.0:
            continue
        vel = getattr(o, "velocity", None)
        vx = float(getattr(vel, "x", 0.0)) if vel is not None else 0.0
        vy = float(getattr(vel, "y", 0.0)) if vel is not None else 0.0
        th = float(getattr(o, "theta", 0.0))
        length = max(float(getattr(o, "length", 2.0)), 0.3)
        width = max(float(getattr(o, "width", 1.5)), 0.3)
        cands.append((d, x, y, vx, vy, th, length, width))

    cands.sort(key=lambda item: item[0])
    for i, item in enumerate(cands[:max_obs]):
        out[i] = item[1:]
    return out


def _extract_route_centerlines(
    msg, max_lanes: int = 3, n_pts: int = 24,
) -> np.ndarray:
    """Extract up to ``max_lanes`` curved centerlines ``(max_lanes, n_pts, 2)`` in base_link."""
    out = np.full((max_lanes, n_pts, 2), np.nan, dtype=np.float32)
    cls = getattr(msg, "center_line", None) or []
    lane_i = 0
    for cl in cls:
        if lane_i >= max_lanes:
            break
        raw_pts = getattr(cl, "point", None) or []
        xy: list[tuple[float, float]] = []
        for p in raw_pts:
            pt = getattr(p, "point", p)
            x = float(getattr(pt, "x", 0.0))
            y = float(getattr(pt, "y", 0.0))
            if -25.0 <= x <= 65.0 and abs(y) <= 45.0:
                xy.append((x, y))
        if len(xy) < 2:
            continue
        arr = np.asarray(xy, dtype=np.float32)
        idx = np.linspace(0, len(arr) - 1, n_pts)
        idx_lo = np.floor(idx).astype(np.int32)
        idx_hi = np.minimum(idx_lo + 1, len(arr) - 1)
        frac = (idx - idx_lo)[:, None]
        out[lane_i] = (1.0 - frac) * arr[idx_lo] + frac * arr[idx_hi]
        lane_i += 1
    return out


def fuse_trailer_hitch_rk4(
    ego: np.ndarray,
    tr_ang_deg: np.ndarray,
    tr_flg: np.ndarray,
    timestamps: np.ndarray,
    lidar_sign: float = -1.0,
    max_valid_deg: float = 58.0,
    gate_deg: float = 15.0,
    alpha: float = 0.20,
) -> np.ndarray:
    """Innovation-gated RK4 + LiDAR complementary observer for hitch = yaw1 - yaw2 (rad).

    Rejects single-frame / burst ``±65°`` LiDAR saturation spikes while staying
    smoothly locked to real yard turns via the verified ``robotruck`` RK4 ODE.
    """
    n = len(ego)
    hitch = np.zeros((n,), dtype=np.float32)
    if n == 0:
        return hitch
    # Initialize yaw2 from first non-saturated valid reading if near start, else straight.
    yaw2 = float(ego[0, 2])
    if tr_flg[0] != 0 and abs(float(tr_ang_deg[0])) < max_valid_deg:
        yaw2 = _wrap(float(ego[0, 2]) - lidar_sign * math.radians(float(tr_ang_deg[0])))
    hitch[0] = _wrap(float(ego[0, 2]) - yaw2)

    consist_buf: list[float] = []
    for i in range(1, n):
        dt = max(float(timestamps[i] - timestamps[i - 1]), 1e-3)
        v_avg = 0.5 * float(ego[i - 1, 3] + ego[i, 3])
        yaw1_prev = float(ego[i - 1, 2])
        yaw1_curr = float(ego[i, 2])
        yaw2_pred = _step_trailer_rk4(yaw1_prev, yaw1_curr, yaw2, v_avg, dt)
        h_pred = _wrap(yaw1_curr - yaw2_pred)

        raw_d = float(tr_ang_deg[i])
        if int(tr_flg[i]) != 0 and abs(raw_d) < max_valid_deg:
            z = lidar_sign * math.radians(raw_d)
            consist_buf.append(z)
            if len(consist_buf) > 5:
                consist_buf.pop(0)
            innov = _wrap(z - h_pred)
            stable = (
                len(consist_buf) == 5
                and (max(consist_buf) - min(consist_buf)) <= math.radians(6.0)
            )
            if abs(innov) <= math.radians(gate_deg) or stable:
                h_fused = _wrap(h_pred + alpha * innov)
                yaw2 = _wrap(yaw1_curr - h_fused)
            else:
                yaw2 = yaw2_pred
        else:
            consist_buf.clear()
            yaw2 = yaw2_pred
        hitch[i] = _wrap(yaw1_curr - yaw2)
    return hitch


def _extract_road_y_bounds(msg) -> tuple[float, float]:
    """Estimate local drivable corridor [y_min, y_max] from road_edge polylines."""
    edges = getattr(msg, "road_edge", None) or []
    left_ys: list[float] = []
    right_ys: list[float] = []
    for edge in edges:
        pts = None
        for attr in ("points", "curve_point", "line_point", "point"):
            val = getattr(edge, attr, None)
            if val:
                pts = val
                break
        if not pts:
            for fd, val in edge.ListFields():
                if fd.label == fd.LABEL_REPEATED and len(val) > 0:
                    pts = val
                    break
        if not pts:
            continue
        for p in pts:
            x = float(getattr(p, "x", 0.0))
            y = float(getattr(p, "y", 0.0))
            if -5.0 <= x <= 35.0:
                if y > 0.5:
                    left_ys.append(y)
                elif y < -0.5:
                    right_ys.append(y)
    y_max = float(np.percentile(left_ys, 15)) if len(left_ys) >= 3 else 5.625
    y_min = float(np.percentile(right_ys, 85)) if len(right_ys) >= 3 else -5.625
    y_max = max(2.2, min(12.0, y_max))
    y_min = min(-2.2, max(-12.0, y_min))
    return y_min, y_max


def parse_one_record(rec_path: Path, max_obs: int = 16) -> dict | None:
    """Parse one 60 s ``ad.record`` into aligned 10 Hz numpy arrays."""
    poses_t: list[float] = []
    poses_val: list[tuple[float, float, float, float, float]] = []
    trailer_t: list[float] = []
    trailer_val: list[tuple[float, int]] = []
    guard_t: list[float] = []
    guard_val: list[np.ndarray] = []
    obs_t: list[float] = []
    obs_val: list[np.ndarray] = []
    road_t: list[float] = []
    road_val: list[tuple[float, float]] = []
    cl_val: list[np.ndarray] = []

    rec = Record(str(rec_path))
    for topic, msg, t_ns in rec.read_messages(topics=list(CHANNELS)):
        ts = float(t_ns) * 1e-9
        if topic == "/hirain/localization/global_pose":
            pos = getattr(msg, "position_enu", None)
            if pos is None:
                continue
            x = float(getattr(pos, "x", 0.0))
            y = float(getattr(pos, "y", 0.0))
            yaw = _extract_yaw_from_pose(msg)
            vv = getattr(msg, "linear_velocity_vrf", None) or getattr(msg, "linear_velocity", None)
            vx = float(getattr(vv, "x", 0.0)) if vv is not None else 0.0
            vy = float(getattr(vv, "y", 0.0)) if vv is not None else 0.0
            av = getattr(msg, "linear_acceleration_vrf", None)
            ax = float(getattr(av, "x", 0.0)) if av is not None else 0.0
            poses_t.append(ts)
            poses_val.append((x, y, yaw, math.hypot(vx, vy), ax))
        elif topic == "/hirain/perception/lidar_trailer_angle":
            ang = float(getattr(msg, "TrailerAngle", 0.0))
            flg = int(getattr(msg, "TrailerFlag", 0))
            trailer_t.append(ts)
            trailer_val.append((ang, flg))
        elif topic == "/hirain/flowdrive/planner/trajectories":
            guard_t.append(ts)
            guard_val.append(_extract_guard_traj(msg))
        elif topic == "/hirain/perception/lidar_tracking_obstacles":
            obs_t.append(ts)
            obs_val.append(_extract_obstacles_local(msg, max_obs=max_obs))
        elif topic == "/hirain/perception/corrected_route_line":
            road_t.append(ts)
            road_val.append(_extract_road_y_bounds(msg))
            cl_val.append(_extract_route_centerlines(msg))

    if len(poses_t) < 20:
        return None

    pt = np.asarray(poses_t, dtype=np.float64)
    pv = np.asarray(poses_val, dtype=np.float32)  # (P, 5): x, y, yaw, speed, ax
    # Sample at 10 Hz using pose timeline
    t_grid = np.arange(pt[0], pt[-1] - 1e-4, 0.1, dtype=np.float64)
    n_t = len(t_grid)
    if n_t < 10:
        return None

    def _nearest_idx(src_t: list[float]) -> np.ndarray | None:
        if not src_t:
            return None
        arr = np.asarray(src_t, dtype=np.float64)
        idx = np.searchsorted(arr, t_grid)
        idx = np.clip(idx, 0, len(arr) - 1)
        prev = np.clip(idx - 1, 0, len(arr) - 1)
        choose_prev = np.abs(arr[prev] - t_grid) < np.abs(arr[idx] - t_grid)
        return np.where(choose_prev, prev, idx)

    p_idx = _nearest_idx(poses_t)
    ego = pv[p_idx]  # (T, 5)

    tr_ang = np.zeros((n_t,), dtype=np.float32)
    tr_flg = np.zeros((n_t,), dtype=np.int32)
    tr_idx = _nearest_idx(trailer_t)
    if tr_idx is not None:
        tr_arr = np.asarray(trailer_val, dtype=np.float32)
        tr_ang = tr_arr[tr_idx, 0]
        tr_flg = tr_arr[tr_idx, 1].astype(np.int32)

    guard = np.full((n_t, 8, 4), np.nan, dtype=np.float32)
    g_idx = _nearest_idx(guard_t)
    if g_idx is not None:
        g_arr = np.stack(guard_val, axis=0)
        guard = g_arr[g_idx]

    obs = np.zeros((n_t, max_obs, 7), dtype=np.float32)
    obs[:, :, :2] = 1e4
    o_idx = _nearest_idx(obs_t)
    if o_idx is not None:
        o_arr = np.stack(obs_val, axis=0)
        obs = o_arr[o_idx]

    road = np.tile(np.array([-5.625, 5.625], dtype=np.float32), (n_t, 1))
    centerlines = np.full((n_t, 3, 24, 2), np.nan, dtype=np.float32)
    r_idx = _nearest_idx(road_t)
    if r_idx is not None:
        r_arr = np.asarray(road_val, dtype=np.float32)
        road = r_arr[r_idx]
        c_arr = np.stack(cl_val, axis=0)
        centerlines = c_arr[r_idx]

    hitch_fused = fuse_trailer_hitch_rk4(
        ego, tr_ang, tr_flg, t_grid, lidar_sign=-1.0,
    )

    return {
        "slice_id": rec_path.parent.name,
        "timestamps": t_grid.astype(np.float64),
        "ego": ego,
        "trailer_angle_raw": tr_ang,
        "trailer_flag": tr_flg,
        "trailer_hitch_fused": hitch_fused,
        "guard_traj": guard,
        "obstacles": obs,
        "road_bounds": road,
        "route_centerlines": centerlines,
    }


def validate_rk4_vs_lidar(slices: list[dict]) -> dict:
    """Validate robotruck RK4 trailer ODE against recorded LiDAR trailer angles."""
    all_raw = np.concatenate([s["trailer_angle_raw"] for s in slices])
    all_flg = np.concatenate([s["trailer_flag"] for s in slices])
    valid_raw = all_raw[np.isfinite(all_raw) & (np.abs(all_raw) > 1e-6)]
    if valid_raw.size == 0:
        return {"valid_samples": 0, "note": "No non-zero TrailerAngle found"}

    # Auto-detect units: if P99 > 1.5, values are in degrees.
    is_deg = float(np.percentile(np.abs(valid_raw), 99)) > 1.5
    scale_to_rad = math.pi / 180.0 if is_deg else 1.0

    errs_pos: list[float] = []
    errs_neg: list[float] = []
    for s in slices:
        ego = s["ego"]
        raw = s["trailer_angle_raw"] * scale_to_rad
        t = s["timestamps"]
        # Only propagate on slices with non-trivial motion and valid initial hitch
        if float(np.max(ego[:, 3])) < 1.0:
            continue
        for sign, bucket in ((1.0, errs_pos), (-1.0, errs_neg)):
            flg = s["trailer_flag"]
            yaw2 = None
            for i in range(len(t)):
                if flg[i] == 0 or abs(raw[i]) <= 1e-5:
                    yaw2 = None
                    continue
                if yaw2 is None or i == 0:
                    yaw2 = _wrap(float(ego[i, 2]) - sign * float(raw[i]))
                    continue
                dt = max(float(t[i] - t[i - 1]), 1e-3)
                v_avg = 0.5 * float(ego[i - 1, 3] + ego[i, 3])
                yaw2 = _step_trailer_rk4(float(ego[i - 1, 2]), float(ego[i, 2]), yaw2, v_avg, dt)
                pred_hitch = _wrap(float(ego[i, 2]) - yaw2)
                meas_hitch = sign * float(raw[i])
                bucket.append(abs(math.degrees(_wrap(pred_hitch - meas_hitch))))

    e_pos = np.asarray(errs_pos, dtype=np.float64)
    e_neg = np.asarray(errs_neg, dtype=np.float64)
    best_sign = "+1 (yaw1 - yaw2)" if np.mean(e_pos) <= np.mean(e_neg) else "-1 (yaw2 - yaw1)"
    best = e_pos if np.mean(e_pos) <= np.mean(e_neg) else e_neg
    deg_scale = 1.0 if is_deg else 180.0 / math.pi
    alt = e_neg if best is e_pos else e_pos
    return {
        "detected_unit": "degrees" if is_deg else "radians",
        "best_sign_convention": best_sign,
        "valid_nonzero_frames": int(valid_raw.size),
        "flag_nonzero_frames": int(np.sum(all_flg != 0)),
        "p99_abs_angle_deg": float(np.percentile(np.abs(valid_raw) * deg_scale, 99)),
        "rk4_mae_deg": float(np.mean(best)) if best.size else float("nan"),
        "rk4_median_deg": float(np.median(best)) if best.size else float("nan"),
        "rk4_p90_deg": float(np.percentile(best, 90)) if best.size else float("nan"),
        "rk4_alt_sign_mae_deg": float(np.mean(alt)) if best.size else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records-dir", default="/data/datasets/AD_Datasets/HR/truck_20261214",
    )
    parser.add_argument(
        "--out", default="/data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz",
    )
    parser.add_argument("--summary-json", default="results/truck_20261214_profile.json")
    parser.add_argument("--max-slices", type=int, default=0, help="0 = all slices")
    args = parser.parse_args()

    root = Path(args.records_dir)
    rec_paths = sorted(root.glob("*/ad.record"))
    if args.max_slices > 0:
        rec_paths = rec_paths[: args.max_slices]
    print(f"Found {len(rec_paths)} ad.record slices under {root}")

    t0 = time.perf_counter()
    slices: list[dict] = []
    slice_stats: list[dict] = []

    for idx, rp in enumerate(rec_paths):
        parsed = parse_one_record(rp)
        if parsed is None:
            continue
        slices.append(parsed)
        ego = parsed["ego"]
        obs = parsed["obstacles"]
        d_obs = np.linalg.norm(obs[:, :, :2], axis=-1)
        min_obs_d = float(np.min(d_obs))
        yaw_span_deg = float(np.degrees(np.sum(np.abs(np.diff(np.unwrap(ego[:, 2]))))))
        max_v = float(np.max(ego[:, 3]))
        mean_v = float(np.mean(ego[:, 3]))
        guard_valid_ratio = float(np.mean(np.all(np.isfinite(parsed["guard_traj"]), axis=(1, 2))))
        slice_stats.append({
            "slice_id": parsed["slice_id"],
            "frames": int(len(ego)),
            "mean_v_mps": round(mean_v, 2),
            "max_v_mps": round(max_v, 2),
            "yaw_cum_deg": round(yaw_span_deg, 1),
            "min_obs_dist_m": round(min_obs_d, 2),
            "guard_valid_ratio": round(guard_valid_ratio, 3),
        })
        if (idx + 1) % 15 == 0 or (idx + 1) == len(rec_paths):
            print(f"  [{idx + 1}/{len(rec_paths)}] elapsed={time.perf_counter() - t0:.1f}s")

    rk4_report = validate_rk4_vs_lidar(slices)

    # Save concatenated compact NPZ with slice offsets
    offsets = np.zeros((len(slices) + 1,), dtype=np.int64)
    for i, s in enumerate(slices):
        offsets[i + 1] = offsets[i] + len(s["ego"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        slice_ids=np.asarray([s["slice_id"] for s in slices]),
        slice_offsets=offsets,
        timestamps=np.concatenate([s["timestamps"] for s in slices]),
        ego=np.concatenate([s["ego"] for s in slices], axis=0),
        trailer_angle_raw=np.concatenate([s["trailer_angle_raw"] for s in slices]),
        trailer_flag=np.concatenate([s["trailer_flag"] for s in slices]),
        trailer_hitch_fused=np.concatenate([s["trailer_hitch_fused"] for s in slices]),
        guard_traj=np.concatenate([s["guard_traj"] for s in slices], axis=0),
        obstacles=np.concatenate([s["obstacles"] for s in slices], axis=0),
        road_bounds=np.concatenate([s["road_bounds"] for s in slices], axis=0),
        route_centerlines=np.concatenate([s["route_centerlines"] for s in slices], axis=0),
    )

    # Rank top-10 hardest slices (high yaw turns + close obstacles + moving)
    hard_slices = sorted(
        [st for st in slice_stats if st["max_v_mps"] >= 2.0],
        key=lambda st: (st["yaw_cum_deg"] / 30.0) + max(0.0, 12.0 - st["min_obs_dist_m"]),
        reverse=True,
    )[:10]

    total_frames = int(offsets[-1])
    all_v = np.concatenate([s["ego"][:, 3] for s in slices])
    summary = {
        "records_dir": str(root),
        "cache_path": str(out_path),
        "cache_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "num_slices": len(slices),
        "total_frames_10hz": total_frames,
        "duration_min": round(total_frames / 600.0, 1),
        "speed_mps": {
            "mean": round(float(np.mean(all_v)), 2),
            "p50": round(float(np.median(all_v)), 2),
            "p90": round(float(np.percentile(all_v, 90)), 2),
            "max": round(float(np.max(all_v)), 2),
        },
        "rk4_vs_lidar_trailer": rk4_report,
        "top10_hard_slices": hard_slices,
    }
    sum_path = Path(args.summary_json)
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EXTRACTION & RK4 TRAILER VALIDATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

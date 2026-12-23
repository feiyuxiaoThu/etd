"""Evaluate real recorded FlowDrive GuardModel vs MPPI vs OT-MPC on HR ``robotruck`` KPI route.

Consumes the 10 Hz cache produced by ``scripts/extract_hr_kpi_route.py``
(e.g. ``/data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz``), selects
moving frames where onboard GuardModel trajectories and obstacles are active,
and compares three planners on the exact ``robotruck`` 49t articulated model
(8-disc tractor+13m trailer exact OBB + RK4 trailer kinematics):

* ``GuardModel-Raw``   — recorded onboard ``/hirain/flowdrive/planner/trajectories``
* ``GuardModel+MPPI``  — single-mean MPPI (``N=1``) post-processing
* ``GuardModel+OTMPC`` — arXiv:2605.02147 SCD OT-MPC post-processing + MRM gate

Usage::

    .venv/bin/python scripts/eval_hr_kpi_guardmodel.py \
        --cache /data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz \
        --max-frames 120
"""

from __future__ import annotations

import argparse
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from etd.planning.scd import SCDConfig, decode_knots
from etd.planning.truck import (
    MPPITruckPostProcessor,
    OTMPCTruckPostProcessor,
    TruckModel,
    TruckPlannerConfig,
    TruckScenario,
    generate_e2e_truck_priors,
    mrm_brake_knots,
    waypoints_to_knots,
    wrap_angle,
)

GUARD_REL_TIMES = jnp.array([0.5 * (i + 1) for i in range(8)], dtype=jnp.float32)


# Ego-Local 2D curved corridor SDF grid parameters (meters)
SDF_X_MIN, SDF_X_MAX = -24.0, 56.0
SDF_Y_MIN, SDF_Y_MAX = -24.0, 24.0
SDF_RES = 0.5
_GRID_X = np.arange(SDF_X_MIN, SDF_X_MAX, SDF_RES, dtype=np.float32) + 0.5 * SDF_RES
_GRID_Y = np.arange(SDF_Y_MIN, SDF_Y_MAX, SDF_RES, dtype=np.float32) + 0.5 * SDF_RES
_GX, _GY = np.meshgrid(_GRID_X, _GRID_Y, indexing="ij")  # (160, 96)
_SDF_ORIGIN = jnp.array([SDF_X_MIN, SDF_Y_MIN], dtype=jnp.float32)


def build_corridor_map_sdf(
    centerlines: np.ndarray,
    lane_half_width: float = 3.25,
) -> np.ndarray | None:
    """Build Ego-Local 2D signed distance grid from curved ``route_centerlines`` ``(L, P, 2)``.

    Positive inside the drivable corridor (distance to corridor boundary), negative outside.
    Returns ``None`` if no valid centerline segments exist.
    """
    segs_a: list[np.ndarray] = []
    segs_b: list[np.ndarray] = []
    for lane in centerlines:
        valid = np.all(np.isfinite(lane), axis=-1)
        pts = lane[valid]
        if len(pts) >= 2:
            segs_a.append(pts[:-1])
            segs_b.append(pts[1:])
    if not segs_a:
        return None
    a = np.concatenate(segs_a, axis=0)  # (S, 2)
    b = np.concatenate(segs_b, axis=0)  # (S, 2)
    ab = b - a                          # (S, 2)
    ab2 = np.maximum(np.sum(ab * ab, axis=-1), 1e-6)  # (S,)

    px = _GX[:, :, None] - a[None, None, :, 0]
    py = _GY[:, :, None] - a[None, None, :, 1]
    proj = px * ab[None, None, :, 0] + py * ab[None, None, :, 1]
    t = np.clip(proj / ab2[None, None, :], 0.0, 1.0)
    dx = px - t * ab[None, None, :, 0]
    dy = py - t * ab[None, None, :, 1]
    min_d = np.sqrt(np.min(dx * dx + dy * dy, axis=-1))  # (160, 96)
    return (lane_half_width - min_d).astype(np.float32)


def filter_ego_self_obstacles(
    obs: np.ndarray,
    ego_local: jnp.ndarray,
    model: TruckModel,
) -> tuple[np.ndarray, int]:
    """Filter LiDAR OBBs that interpenetrate ego tractor+trailer at t=0 (self-detections)."""
    discs = np.asarray(model.footprint_centers(ego_local[:2], ego_local[2], ego_local[6]))
    radii = np.asarray(model.disc_radii)
    out = obs.copy()
    n_filtered = 0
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
        min_gap = float(np.min((outside + inside) - radii))
        rel_speed = math.hypot(float(vx), float(vy))
        if min_gap < 0.05 and rel_speed < 2.0:
            out[k, :2] = 1e4
            out[k, 2:4] = 0.0
            n_filtered += 1
    return out, n_filtered


def _eval_rollout_metrics(
    scenario: TruckScenario,
    ego_local: jnp.ndarray,
    u_seq: jnp.ndarray,
) -> dict[str, float]:
    """Compute 49t tractor & 13m trailer OBB clearance, DAC, hitch, comfort, progress."""
    traj = scenario.model.rollout(ego_local, jnp.clip(u_seq, -1.0, 1.0))  # (H, 7)
    pos = traj[:, :2]
    yaw1 = traj[:, 2]
    vel = traj[:, 3]
    acc = traj[:, 4]
    steer = traj[:, 5]
    yaw2 = traj[:, 6]

    discs = scenario.model.footprint_centers(pos, yaw1, yaw2)  # (H, 8, 2)
    disc_r = scenario.model.disc_radii  # (8,)
    obs_traj = scenario.obstacle_positions_over_horizon(u_seq.shape[0])  # (H, K, 2)
    diff = discs[:, :, None, :] - obs_traj[:, None, :, :]  # (H, 8, K, 2)

    c_o = jnp.cos(scenario.obstacle_yaws)[None, None, :]
    s_o = jnp.sin(scenario.obstacle_yaws)[None, None, :]
    lx = diff[..., 0] * c_o + diff[..., 1] * s_o
    ly = -diff[..., 0] * s_o + diff[..., 1] * c_o
    hx = 0.5 * scenario.obstacle_sizes[None, None, :, 0]
    hy = 0.5 * scenario.obstacle_sizes[None, None, :, 1]
    qx = jnp.abs(lx) - hx
    qy = jnp.abs(ly) - hy
    outside = jnp.hypot(jnp.maximum(qx, 0.0), jnp.maximum(qy, 0.0))
    inside = jnp.minimum(jnp.maximum(qx, qy), 0.0)
    gaps = (outside + inside) - disc_r[None, :, None]  # (H, 8, K)

    trc_gap = float(jnp.min(gaps[:, :3, :]))
    trl_gap = float(jnp.min(gaps[:, 3:, :]))
    min_gap = min(trc_gap, trl_gap)

    y_discs = discs[..., 1]
    r_b = disc_r[None, :]
    road_margin = float(
        jnp.min(
            jnp.minimum(
                y_discs - r_b - scenario.lane_y_min,
                scenario.lane_y_max - (y_discs + r_b),
            )
        )
    )
    max_hitch_deg = float(jnp.rad2deg(jnp.max(jnp.abs(wrap_angle(yaw1 - yaw2)))))
    max_alat = float(jnp.max(jnp.abs(scenario.model.lateral_accel(vel, steer))))
    max_jerk = float(jnp.max(jnp.abs(jnp.diff(acc) / scenario.model.dt)))
    progress = float(jnp.linalg.norm(pos[-1]))

    return {
        "coll": float(min_gap < 0.0),
        "trl_coll": float(trl_gap < 0.0),
        "dac_ok": float(road_margin >= 0.0),
        "trc_gap": trc_gap,
        "trl_gap": trl_gap,
        "max_hitch": max_hitch_deg,
        "max_alat": max_alat,
        "max_jerk": max_jerk,
        "progress": progress,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        default="/data/datasets/AD_Datasets/HR/truck_20261214_kpi_cache.npz",
    )
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=10, help="Sample every N 10Hz frames")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--hitch-sign",
        type=float,
        default=1.0,
        help="Sign for trailer yaw2 = sign * hitch_rad (-1: yaw1-yaw2, +1: yaw2-yaw1)",
    )
    parser.add_argument(
        "--lane-half-width",
        type=float,
        default=3.25,
        help="Half-width (m) of curved corridor around route_centerlines",
    )
    parser.add_argument(
        "--hard-slices-only",
        action="store_true",
        help="Evaluate only on the top GuardModel-active curved slices (113000/112600/113500)",
    )
    args = parser.parse_args()

    data = np.load(args.cache, allow_pickle=False)
    ego_all = data["ego"]                         # (N, 5): x, y, yaw, speed, ax
    hitch_fused = data["trailer_hitch_fused"]     # (N,) rad, yaw1 - yaw2 (RK4+LiDAR gated)
    guard_all = data["guard_traj"]                # (N, 8, 4) in base_link
    obs_all = data["obstacles"]                   # (N, 16, 7) in base_link
    road_all = data["road_bounds"]                # (N, 2)
    cl_all = data["route_centerlines"]            # (N, 3, 24, 2) in base_link
    slice_ids = data["slice_ids"]
    slice_offsets = data["slice_offsets"]

    # Select moving frames with valid recorded GuardModel trajectory and nearby obstacles.
    guard_ok = np.all(np.isfinite(guard_all), axis=(1, 2))
    obs_dist = np.min(np.linalg.norm(obs_all[:, :, :2], axis=-1), axis=1)
    moving = ego_all[:, 3] >= 1.5
    near_obs = obs_dist <= 35.0
    mask = guard_ok & moving & near_obs
    if args.hard_slices_only:
        hard_set = {"20261214113000", "20261214112600", "20261214113500"}
        hard_mask = np.zeros(len(ego_all), dtype=bool)
        for si, sid in enumerate(slice_ids):
            if str(sid) in hard_set:
                hard_mask[int(slice_offsets[si]) : int(slice_offsets[si + 1])] = True
        mask = mask & hard_mask
    cand_idx = np.flatnonzero(mask)
    sel_idx = cand_idx[:: max(args.stride, 1)][: args.max_frames]
    print(
        f"Selected {len(sel_idx)} moving GuardModel KPI frames with obstacles <=35m "
        f"(pool={len(cand_idx)} / total={len(ego_all)}, hard_only={args.hard_slices_only})"
    )
    if len(sel_idx) == 0:
        raise RuntimeError("No valid moving GuardModel frames found in cache")

    model = TruckModel()  # exact real robotruck vehicle_param.yaml defaults
    cfg = TruckPlannerConfig(
        horizon=40,
        n_knots=8,
        scd=SCDConfig(
            n_particles=12,
            n_proposals=128,
            n_iterations=4,
            beta=0.15,
            epsilon=0.05,
            eta=0.5,
            sigma=0.25,
            global_ratio=0.2,
            global_sigma=0.45,
        ),
    )
    mppi = MPPITruckPostProcessor(cfg)
    otmpc = OTMPCTruckPostProcessor(cfg)
    basis = otmpc.basis

    total_self_filtered = 0

    def _build_frame(fi: int):
        nonlocal total_self_filtered
        v0 = float(ego_all[fi, 3])
        ax0 = float(np.clip(ego_all[fi, 4], model.a_min, model.a_max))
        # Use innovation-gated RK4+LiDAR fused hitch angle (yaw1 - yaw2 in rad).
        # In ego-local frame (yaw1 = 0), yaw2 = -hitch_fused.
        h_rad = float(hitch_fused[fi])
        ego_local = jnp.array(
            [0.0, 0.0, 0.0, v0, ax0, 0.0, -h_rad],
            dtype=jnp.float32,
        )
        g_pts = guard_all[fi]  # (8, 4)
        cruise_v = max(float(np.nanmedian(g_pts[:, 3])), v0, 0.0)
        obs_clean, n_filt = filter_ego_self_obstacles(obs_all[fi], ego_local, model)
        total_self_filtered += n_filt
        y_min, y_max = float(road_all[fi, 0]), float(road_all[fi, 1])
        sdf_np = build_corridor_map_sdf(cl_all[fi], lane_half_width=args.lane_half_width)
        sdf_grid = jnp.asarray(sdf_np) if sdf_np is not None else None
        scen = TruckScenario(
            initial_state=ego_local,
            cruise_speed=cruise_v,
            lane_y_min=y_min,
            lane_y_max=y_max,
            obstacles=jnp.asarray(obs_clean[:, :2]),
            obstacle_radii=jnp.zeros((obs_clean.shape[0],), dtype=jnp.float32),
            obstacle_velocities=jnp.asarray(obs_clean[:, 2:4]),
            obstacle_yaws=jnp.asarray(obs_clean[:, 4]),
            obstacle_sizes=jnp.asarray(np.maximum(obs_clean[:, 5:7], 0.3)),
            map_sdf_grid=sdf_grid,
            map_sdf_origin=_SDF_ORIGIN if sdf_grid is not None else None,
            map_sdf_res=SDF_RES,
            model=model,
            safe_margin=0.5,
            prior_weight=1.0,
        )
        guard_knots = waypoints_to_knots(
            ego_local, jnp.asarray(g_pts[None, :, :]), GUARD_REL_TIMES, model, basis,
        )
        rule_priors = generate_e2e_truck_priors(ego_local, scen, basis)
        priors = jnp.concatenate([guard_knots, rule_priors], axis=0)
        return ego_local, scen, guard_knots[0], priors

    # Warmup JIT on frame 0
    e0, s0, gk0, pr0 = _build_frame(int(sel_idx[0]))
    k0 = jax.random.key(args.seed)
    mppi.plan(k0, mppi.reset(k0, s0), s0, e0, pr0)
    otmpc.plan(k0, otmpc.reset(k0, s0), s0, e0, pr0)

    names = ("GuardModel-Raw", "GuardModel+MPPI", "GuardModel+OTMPC")
    agg: dict[str, list[dict[str, float]]] = {n: [] for n in names}
    times: dict[str, list[float]] = {n: [] for n in names}
    mrms: dict[str, int] = {n: 0 for n in names}

    for i, fi in enumerate(sel_idx):
        ego_l, scen, g_knot, priors = _build_frame(int(fi))
        key = jax.random.key(args.seed + i)

        # 1. GuardModel-Raw (recorded tractor trajectory rolled out with 13m trailer)
        u_raw = decode_knots(g_knot, basis, control_dim=2)
        agg["GuardModel-Raw"].append(_eval_rollout_metrics(scen, ego_l, u_raw))
        times["GuardModel-Raw"].append(0.0)

        # 2. GuardModel+MPPI
        t0 = time.perf_counter()
        _, st_m, info_m = mppi.plan(key, mppi.reset(key, scen), scen, ego_l, priors)
        chosen_m = (
            mrm_brake_knots(ego_l, scen, basis)
            if bool(info_m["mrm_triggered"])
            else st_m.knots[0]
        )
        chosen_m = jax.block_until_ready(chosen_m)
        times["GuardModel+MPPI"].append((time.perf_counter() - t0) * 1e3)
        if bool(info_m["mrm_triggered"]):
            mrms["GuardModel+MPPI"] += 1
        agg["GuardModel+MPPI"].append(
            _eval_rollout_metrics(scen, ego_l, decode_knots(chosen_m, basis, control_dim=2))
        )

        # 3. GuardModel+OTMPC
        t0 = time.perf_counter()
        _, st_o, info_o = otmpc.plan(key, otmpc.reset(key, scen), scen, ego_l, priors)
        costs_o, safe_o = scen.evaluate_knots(ego_l, st_o.knots, basis, priors)
        if bool(jnp.any(safe_o)):
            best_i = int(jnp.argmin(jnp.where(safe_o, costs_o, jnp.inf)))
            chosen_o = st_o.knots[best_i]
        else:
            chosen_o = mrm_brake_knots(ego_l, scen, basis)
        chosen_o = jax.block_until_ready(chosen_o)
        times["GuardModel+OTMPC"].append((time.perf_counter() - t0) * 1e3)
        if bool(info_o["mrm_triggered"]):
            mrms["GuardModel+OTMPC"] += 1
        agg["GuardModel+OTMPC"].append(
            _eval_rollout_metrics(scen, ego_l, decode_knots(chosen_o, basis, control_dim=2))
        )

    header = (
        f"{'planner':<18} {'N':>4} {'coll%':>6} {'trl_c%':>7} {'dac%':>6} "
        f"{'trc_p10':>8} {'trl_p10':>8} {'hitch°':>7} {'alat':>6} "
        f"{'prog_m':>7} {'mrm':>4} {'ms':>6}"
    )
    print()
    print(header)
    print("-" * len(header))
    for name in names:
        rows = agg[name]
        n = len(rows)
        coll_pct = 100.0 * sum(r["coll"] for r in rows) / n
        trl_c_pct = 100.0 * sum(r["trl_coll"] for r in rows) / n
        dac_pct = 100.0 * sum(r["dac_ok"] for r in rows) / n
        trc_p10 = float(np.percentile([r["trc_gap"] for r in rows], 10))
        trl_p10 = float(np.percentile([r["trl_gap"] for r in rows], 10))
        max_hitch = float(np.percentile([r["max_hitch"] for r in rows], 95))
        max_alat = float(np.percentile([r["max_alat"] for r in rows], 95))
        mean_prog = float(np.mean([r["progress"] for r in rows]))
        med_ms = float(np.median(times[name]))
        print(
            f"{name:<18} {n:>4d} {coll_pct:>5.1f}% {trl_c_pct:>6.1f}% {dac_pct:>5.1f}% "
            f"{trc_p10:>8.2f} {trl_p10:>8.2f} {max_hitch:>7.1f} {max_alat:>6.2f} "
            f"{mean_prog:>7.1f} {mrms[name]:>4d} {med_ms:>6.1f}"
        )
    print()


if __name__ == "__main__":
    main()

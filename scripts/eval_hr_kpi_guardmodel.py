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
    args = parser.parse_args()

    data = np.load(args.cache, allow_pickle=False)
    ego_all = data["ego"]                         # (N, 5): x, y, yaw, speed, ax
    tr_ang = data["trailer_angle_raw"]            # (N,) deg
    tr_flg = data["trailer_flag"]                 # (N,)
    guard_all = data["guard_traj"]                # (N, 8, 4) in base_link
    obs_all = data["obstacles"]                   # (N, 16, 7) in base_link
    road_all = data["road_bounds"]                # (N, 2)

    # Select moving frames with valid recorded GuardModel trajectory and nearby obstacles.
    guard_ok = np.all(np.isfinite(guard_all), axis=(1, 2))
    obs_dist = np.min(np.linalg.norm(obs_all[:, :, :2], axis=-1), axis=1)
    moving = ego_all[:, 3] >= 1.5
    near_obs = obs_dist <= 35.0
    cand_idx = np.flatnonzero(guard_ok & moving & near_obs)
    sel_idx = cand_idx[:: max(args.stride, 1)][: args.max_frames]
    print(
        f"Selected {len(sel_idx)} moving GuardModel KPI frames with obstacles <=35m "
        f"(pool={len(cand_idx)} / total={len(ego_all)})"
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

    def _build_frame(fi: int):
        v0 = float(ego_all[fi, 3])
        ax0 = float(np.clip(ego_all[fi, 4], model.a_min, model.a_max))
        # Use measured LiDAR hitch angle (deg -> rad) when valid.
        hitch_rad = (
            math.radians(float(tr_ang[fi])) if int(tr_flg[fi]) != 0 else 0.0
        )
        ego_local = jnp.array(
            [0.0, 0.0, 0.0, v0, ax0, 0.0, args.hitch_sign * hitch_rad],
            dtype=jnp.float32,
        )
        g_pts = guard_all[fi]  # (8, 4)
        cruise_v = max(float(np.nanmedian(g_pts[:, 3])), v0, 0.0)
        obs = obs_all[fi]      # (16, 7): x, y, vx, vy, theta, L, W
        y_min, y_max = float(road_all[fi, 0]), float(road_all[fi, 1])
        scen = TruckScenario(
            initial_state=ego_local,
            cruise_speed=cruise_v,
            lane_y_min=y_min,
            lane_y_max=y_max,
            obstacles=jnp.asarray(obs[:, :2]),
            obstacle_radii=jnp.zeros((obs.shape[0],), dtype=jnp.float32),
            obstacle_velocities=jnp.asarray(obs[:, 2:4]),
            obstacle_yaws=jnp.asarray(obs[:, 4]),
            obstacle_sizes=jnp.asarray(np.maximum(obs[:, 5:7], 0.3)),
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

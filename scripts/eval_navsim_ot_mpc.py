"""PDM-style evaluation of OT-MPC (SCD) vs MPPI vs Constant-Velocity on real NAVSIM logs.

Parses real NAVSIM ``.pkl`` annotation dumps (e.g.
``/data/datasets/openscene/navsim_logs/mini/*.pkl``), builds strictly causal
multimodal kinematic priors from the current frame (no future GT leakage),
runs:

* ``CV-Prior`` — causal constant-velocity / yaw-rate extrapolation baseline.
* ``MPPI``     — single-mean MPPI (``N=1``) post-processor in B-spline space.
* ``OT-MPC``   — arXiv:2605.02147 SCD post-processor via :class:`NuPlanOTMPCAdapter`.

and scores each 8-step (4.0 s @ 2 Hz) trajectory against the real future GT
annotations using the PDM composite metric:

    PDM = (5*NC + 5*DAC + 2*TTC + 2*Comfort + EP) / 15

Usage::

    python scripts/eval_navsim_ot_mpc.py \
        --logs-dir /data/datasets/openscene/navsim_logs/mini --max-scenes 100
"""

from __future__ import annotations

import argparse
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from etd.planning.adapters import (
    NUPLAN_PASSENGER_MODEL,
    NuPlanOTMPCAdapter,
    points_world_to_ego,
    trajectory_ego_to_world,
    trajectory_world_to_ego,
    vec_world_to_ego,
    wrap_angle_np,
)
from etd.planning.scd import SCDConfig, decode_knots
from etd.planning.truck import (
    MPPITruckPostProcessor,
    TruckPlannerConfig,
    TruckScenario,
    generate_e2e_truck_priors,
    mrm_brake_knots,
    waypoints_to_knots,
)

NAVSIM_DT = 0.5
NAVSIM_STEPS = 8
HISTORY_FRAMES = 3
EGO_LENGTH = NUPLAN_PASSENGER_MODEL.tractor_length
EGO_WIDTH = NUPLAN_PASSENGER_MODEL.tractor_width
TTC_THRESHOLD_S = 1.0
A_MAX_COMFORT = 4.0
JERK_MAX_COMFORT = 4.0
CORRIDOR_HALF_WIDTH = 3.5


# ---------------------------------------------------------------------------
# NAVSIM .pkl parsing (self-contained, matches contingency_planner contract)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NavsimBox:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    length: float
    width: float


@dataclass(frozen=True)
class NavsimFrame:
    token: str
    scene_token: str
    frame_idx: int
    x: float
    y: float
    yaw: float
    speed: float
    accel: float
    boxes: tuple[NavsimBox, ...]


def _quat_wxyz_to_yaw(q: np.ndarray) -> float:
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def _rot_mat_to_yaw(rot: np.ndarray) -> float:
    return math.atan2(float(rot[1, 0]), float(rot[0, 0]))


def _parse_frame(raw: dict) -> NavsimFrame:
    e2g = np.asarray(raw["ego2global"], dtype=np.float64)
    l2e = np.asarray(raw["lidar2ego"], dtype=np.float64)
    l2g = e2g @ l2e
    l2g_rot = l2g[:3, :3]
    l2g_yaw = _rot_mat_to_yaw(l2g_rot)

    ego_x = float(e2g[0, 3])
    ego_y = float(e2g[1, 3])
    if "ego2global_rotation" in raw:
        ego_yaw = _quat_wxyz_to_yaw(np.asarray(raw["ego2global_rotation"], dtype=np.float64))
    else:
        ego_yaw = _rot_mat_to_yaw(e2g[:3, :3])

    dyn = np.asarray(raw.get("ego_dynamic_state", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    speed = float(math.hypot(dyn[0], dyn[1]))
    accel = float(dyn[2]) if len(dyn) >= 3 else 0.0

    anns = raw.get("anns", {}) or {}
    gt_boxes = np.asarray(anns.get("gt_boxes", np.zeros((0, 7))), dtype=np.float64)
    gt_vel = np.asarray(anns.get("gt_velocity_3d", np.zeros((0, 3))), dtype=np.float64)

    boxes: list[NavsimBox] = []
    for i in range(gt_boxes.shape[0]):
        b = gt_boxes[i]
        p_lidar = np.array([b[0], b[1], b[2], 1.0], dtype=np.float64)
        p_g = l2g @ p_lidar
        if math.hypot(p_g[0] - ego_x, p_g[1] - ego_y) > 70.0:
            continue
        v_lidar = gt_vel[i] if i < gt_vel.shape[0] else np.zeros(3, dtype=np.float64)
        v_g = l2g_rot @ np.nan_to_num(v_lidar, nan=0.0)
        boxes.append(
            NavsimBox(
                x=float(p_g[0]),
                y=float(p_g[1]),
                yaw=float((b[6] + l2g_yaw + math.pi) % (2.0 * math.pi) - math.pi),
                vx=float(v_g[0]),
                vy=float(v_g[1]),
                length=float(max(b[3], 0.3)),
                width=float(max(b[4], 0.3)),
            )
        )

    return NavsimFrame(
        token=str(raw.get("token", "")),
        scene_token=str(raw.get("scene_token", "")),
        frame_idx=int(raw.get("frame_idx", 0)),
        x=ego_x,
        y=ego_y,
        yaw=ego_yaw,
        speed=speed,
        accel=accel,
        boxes=tuple(boxes),
    )


def load_navsim_scenes(
    logs_dir: str | Path,
    max_scenes: int = 100,
    target_frame_tokens: set[str] | None = None,
) -> list[tuple[NavsimFrame, list[NavsimFrame]]]:
    """Load ``(start_frame, future_8_frames)`` pairs from NAVSIM ``.pkl`` logs.

    When ``target_frame_tokens`` is given, matches exact frame tokens (so each
    exported DrivoR prediction aligns to the exact frame it was inferred on).
    Otherwise takes ``frame_idx = HISTORY_FRAMES`` once per ``scene_token``.
    """
    root = Path(logs_dir)
    pkl_files = sorted(root.rglob("*.pkl"))
    scenes: list[tuple[NavsimFrame, list[NavsimFrame]]] = []

    for pkl_path in pkl_files:
        if len(scenes) >= max_scenes:
            break
        with pkl_path.open("rb") as f:
            raw_frames = pickle.load(f)
        if not isinstance(raw_frames, list):
            continue

        by_scene: dict[str, list[dict]] = {}
        for rf in raw_frames:
            tok = str(rf.get("scene_token", ""))
            by_scene.setdefault(tok, []).append(rf)

        for _, flist in by_scene.items():
            if len(scenes) >= max_scenes:
                break
            flist.sort(key=lambda r: int(r.get("frame_idx", 0)))
            if target_frame_tokens is not None:
                for i, rf in enumerate(flist):
                    if len(scenes) >= max_scenes:
                        break
                    ftok = str(rf.get("token", ""))
                    if ftok not in target_frame_tokens:
                        continue
                    if i + NAVSIM_STEPS >= len(flist):
                        continue
                    start_f = _parse_frame(rf)
                    future_fs = [_parse_frame(flist[i + 1 + k]) for k in range(NAVSIM_STEPS)]
                    scenes.append((start_f, future_fs))
            else:
                if len(flist) < HISTORY_FRAMES + 1 + NAVSIM_STEPS:
                    continue
                start_f = _parse_frame(flist[HISTORY_FRAMES])
                future_fs = [
                    _parse_frame(flist[HISTORY_FRAMES + 1 + k])
                    for k in range(NAVSIM_STEPS)
                ]
                scenes.append((start_f, future_fs))

    return scenes


# ---------------------------------------------------------------------------
# Exact 2D OBB SAT & PDM metrics
# ---------------------------------------------------------------------------


def _obb_extent(ax: float, ay: float, yaw: float, length: float, width: float) -> float:
    ux, uy = math.cos(yaw), math.sin(yaw)
    return 0.5 * (length * abs(ax * ux + ay * uy) + width * abs(-ax * uy + ay * ux))


def _obb_separation_gap(
    ax: float, ay: float, ayaw: float, alen: float, awid: float,
    bx: float, by: float, byaw: float, blen: float, bwid: float,
) -> tuple[float, float, float, float]:
    dx, dy = bx - ax, by - ay
    best = (-math.inf, 0.0, 0.0, 0.0)
    for yaw in (ayaw, byaw):
        ux, uy = math.cos(yaw), math.sin(yaw)
        for ex, ey in ((ux, uy), (-uy, ux)):
            sep = dx * ex + dy * ey
            gap = (
                abs(sep)
                - _obb_extent(ex, ey, ayaw, alen, awid)
                - _obb_extent(ex, ey, byaw, blen, bwid)
            )
            if gap > best[0]:
                best = (gap, ex, ey, 1.0 if sep >= 0.0 else -1.0)
    return best


def score_pdm(
    traj_8: np.ndarray,           # (8, 4) [x, y, yaw, v] @ t=0.5..4.0s
    start: NavsimFrame,
    future: list[NavsimFrame],
) -> dict[str, float]:
    """Compute PDM sub-metrics (NC, DAC, TTC, Comfort, EP) and composite score."""
    # 1. NC & TTC against real future GT boxes
    nc = 1.0
    worst_ttc = math.inf
    for k in range(NAVSIM_STEPS):
        px, py, pyaw, pv = (
            float(traj_8[k, 0]),
            float(traj_8[k, 1]),
            float(traj_8[k, 2]),
            float(traj_8[k, 3]),
        )
        t_rel = (k + 1) * NAVSIM_DT
        evx, evy = pv * math.cos(pyaw), pv * math.sin(pyaw)
        for box in future[k].boxes:
            gap, ex, ey, sign = _obb_separation_gap(
                px, py, pyaw, EGO_LENGTH, EGO_WIDTH,
                box.x, box.y, box.yaw, box.length, box.width,
            )
            if gap <= 0.0:
                nc = 0.0
                worst_ttc = min(worst_ttc, t_rel)
            else:
                closing = -sign * ((box.vx - evx) * ex + (box.vy - evy) * ey)
                if closing > 1e-3:
                    worst_ttc = min(worst_ttc, t_rel + gap / closing)

    ttc_ok = 1.0 if worst_ttc >= TTC_THRESHOLD_S else 0.0

    # 2. DAC: distance to human reference polyline <= CORRIDOR_HALF_WIDTH
    ref_pts = np.array(
        [[start.x, start.y]] + [[f.x, f.y] for f in future],
        dtype=np.float64,
    )
    dac = 1.0
    for k in range(NAVSIM_STEPS):
        p = traj_8[k, :2].astype(np.float64)
        min_d = math.inf
        for i in range(len(ref_pts) - 1):
            a, b = ref_pts[i], ref_pts[i + 1]
            ab = b - a
            denom = float(np.dot(ab, ab))
            if denom < 1e-9:
                d = float(np.linalg.norm(p - a))
            else:
                r = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
                d = float(np.linalg.norm(p - (a + r * ab)))
            min_d = min(min_d, d)
        if min_d > CORRIDOR_HALF_WIDTH:
            dac = 0.0
            break

    # 3. EP: progress relative to human future
    d_plan = math.hypot(float(traj_8[-1, 0]) - start.x, float(traj_8[-1, 1]) - start.y)
    d_human = math.hypot(future[-1].x - start.x, future[-1].y - start.y)
    ep = max(0.0, min(1.0, d_plan / max(d_human, 1.0)))

    # 4. Comfort: |a| <= 4.0 and |jerk| <= 4.0
    speeds = np.concatenate([[start.speed], traj_8[:, 3]])
    accels = np.diff(speeds) / NAVSIM_DT
    jerks = np.diff(accels) / NAVSIM_DT
    comfort = (
        1.0
        if (np.all(np.abs(accels) <= A_MAX_COMFORT) and np.all(np.abs(jerks) <= JERK_MAX_COMFORT))
        else 0.0
    )

    pdm = (5.0 * nc + 5.0 * dac + 2.0 * ttc_ok + 2.0 * comfort + ep) / 15.0
    return {
        "nc": nc,
        "dac": dac,
        "ttc": ttc_ok,
        "comfort": comfort,
        "ep": ep,
        "pdm": pdm,
    }


# ---------------------------------------------------------------------------
# Causal multimodal prior & MPPI baseline wrapper
# ---------------------------------------------------------------------------


def build_causal_priors_world(start: NavsimFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build 4 strictly causal multimodal trajectories ``(4, 8, 4)`` in world frame."""
    rel_t = np.arange(1, NAVSIM_STEPS + 1, dtype=np.float32) * NAVSIM_DT
    v0 = max(start.speed, 0.0)
    modes_local = []
    for lat_target, v_scale in ((0.0, 1.0), (2.4, 1.0), (-2.4, 1.0), (0.0, 0.45)):
        v_t = np.full_like(rel_t, v0 * v_scale)
        lx = v_t * rel_t
        # Only propose lateral detours when the vehicle is actually moving.
        lat_scale = 1.0 if v0 >= 0.5 else 0.0
        ly = (lat_target * lat_scale) * np.clip(rel_t / 3.0, 0.0, 1.0)
        modes_local.append(np.stack([lx, ly, np.zeros_like(rel_t), v_t], axis=-1))
    modes_world = trajectory_ego_to_world(
        np.stack(modes_local, axis=0), start.x, start.y, start.yaw,
    )
    return modes_world, rel_t


def load_drivor_cache(cache_path: str | Path) -> dict[str, np.ndarray]:
    """Load exported DrivoR Ego-Local multimodal proposals keyed by ``frame_token``."""
    data = np.load(cache_path, allow_pickle=False)
    tokens = data["frame_tokens"] if "frame_tokens" in data else data["scene_tokens"]
    props = data["proposals_local"]  # (S, K, 8, 3) -> [x, y, heading]
    return {str(tok): props[i] for i, tok in enumerate(tokens)}


def drivor_local_to_world_priors(
    props_local: np.ndarray,   # (K, 8, 3) [x, y, heading] in ego frame @ 0.5s
    start: NavsimFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert DrivoR ``(K, 8, 3)`` Ego-Local proposals to ``(K, 8, 4)`` world frame."""
    rel_t = np.arange(1, NAVSIM_STEPS + 1, dtype=np.float32) * NAVSIM_DT
    k_modes = props_local.shape[0]
    xy = props_local[:, :, :2].astype(np.float64)
    prev_xy = np.concatenate(
        [np.zeros((k_modes, 1, 2), dtype=np.float64), xy[:, :-1, :]],
        axis=1,
    )
    speeds = np.linalg.norm(xy - prev_xy, axis=-1) / NAVSIM_DT  # (K, 8)
    local_4 = np.concatenate(
        [props_local.astype(np.float32), speeds[..., None].astype(np.float32)],
        axis=-1,
    )  # (K, 8, 4)
    return trajectory_ego_to_world(local_4, start.x, start.y, start.yaw), rel_t


def load_map_sdf_cache(
    cache_path: str | Path,
) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Load Ego-Local 2D map SDF grids exported by ``export_navsim_map_sdf.py``."""
    data = np.load(cache_path, allow_pickle=False)
    tokens = data["frame_tokens"]
    grids = data["sdf_grids"]
    origin = data["origin"].astype(np.float32)
    res = float(data["res"])
    return {str(tok): grids[i] for i, tok in enumerate(tokens)}, origin, res


def _extract_obstacles_world(start: NavsimFrame) -> np.ndarray:
    """Return exact OBB array ``(M, 7)``: ``[x, y, vx, vy, yaw, length, width]``."""
    if not start.boxes:
        return np.zeros((0, 7), dtype=np.float32)
    return np.array(
        [
            [b.x, b.y, b.vx, b.vy, b.yaw, b.length, b.width]
            for b in start.boxes
        ],
        dtype=np.float32,
    )


def _resample_40_to_8(traj_40: np.ndarray) -> np.ndarray:
    """Subsample 40-step @ 0.1 s rollout to 8-step @ 0.5 s NAVSIM horizon."""
    idx = np.array([4, 9, 14, 19, 24, 29, 34, 39], dtype=np.int32)
    return traj_40[idx]


def run_mppi_one_scene(
    mppi: MPPITruckPostProcessor,
    start: NavsimFrame,
    priors_world: np.ndarray,
    rel_t: np.ndarray,
    obstacles_world: np.ndarray,
    key: jax.Array,
    max_obstacles: int = 16,
    map_sdf_grid: np.ndarray | None = None,
    map_sdf_origin: np.ndarray | None = None,
    map_sdf_res: float = 0.5,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    model = NUPLAN_PASSENGER_MODEL
    ego_local = jnp.array(
        [0.0, 0.0, 0.0, start.speed, start.accel, 0.0, 0.0], dtype=jnp.float32,
    )
    obs_xy = np.full((max_obstacles, 2), 1e4, dtype=np.float32)
    obs_v = np.zeros((max_obstacles, 2), dtype=np.float32)
    obs_r = np.zeros((max_obstacles,), dtype=np.float32)
    obs_yaw = np.zeros((max_obstacles,), dtype=np.float32)
    obs_size = np.zeros((max_obstacles, 2), dtype=np.float32)
    if len(obstacles_world) > 0:
        local_xy = points_world_to_ego(obstacles_world[:, :2], start.x, start.y, start.yaw)
        order = np.argsort(np.linalg.norm(local_xy, axis=-1))[:max_obstacles]
        n_sel = len(order)
        obs_xy[:n_sel] = local_xy[order]
        obs_v[:n_sel] = vec_world_to_ego(obstacles_world[order, 2:4], start.yaw)
        obs_yaw[:n_sel] = wrap_angle_np(obstacles_world[order, 4] - start.yaw).astype(np.float32)
        obs_size[:n_sel] = obstacles_world[order, 5:7]

    has_map_sdf = map_sdf_grid is not None and map_sdf_origin is not None
    scenario = TruckScenario(
        initial_state=ego_local,
        cruise_speed=max(start.speed, 0.0),
        lane_y_min=-CORRIDOR_HALF_WIDTH,
        lane_y_max=CORRIDOR_HALF_WIDTH,
        obstacles=jnp.asarray(obs_xy),
        obstacle_radii=jnp.asarray(obs_r),
        obstacle_velocities=jnp.asarray(obs_v),
        obstacle_yaws=jnp.asarray(obs_yaw),
        obstacle_sizes=jnp.asarray(obs_size),
        map_sdf_grid=jnp.asarray(map_sdf_grid, dtype=jnp.float32) if has_map_sdf else None,
        map_sdf_origin=jnp.asarray(map_sdf_origin, dtype=jnp.float32) if has_map_sdf else None,
        map_sdf_res=float(map_sdf_res),
        model=model,
        safe_margin=0.35,
        prior_weight=1.5,
        lane_weight=0.0 if has_map_sdf else 0.6,
        yaw_weight=0.0 if has_map_sdf else 15.0,
    )
    basis = mppi.basis
    up_local = trajectory_world_to_ego(priors_world, start.x, start.y, start.yaw)
    up_knots = waypoints_to_knots(
        ego_local, jnp.asarray(up_local), jnp.asarray(rel_t), model, basis,
    )
    rule_priors = generate_e2e_truck_priors(ego_local, scenario, basis)
    priors = jnp.concatenate([up_knots, rule_priors], axis=0)

    st = mppi.reset(key, scenario)
    _, st_out, info = mppi.plan(key, st, scenario, ego_local, priors)
    chosen = (
        mrm_brake_knots(ego_local, scenario, basis)
        if bool(info["mrm_triggered"])
        else st_out.knots[0]
    )
    u_seq = jnp.clip(decode_knots(chosen, basis, control_dim=2), -1.0, 1.0)
    roll = np.asarray(model.rollout(ego_local, u_seq), dtype=np.float32)
    traj_local = np.stack([roll[:, 0], roll[:, 1], roll[:, 2], roll[:, 3]], axis=-1)
    traj_world = trajectory_ego_to_world(traj_local, start.x, start.y, start.yaw)
    ms = (time.perf_counter() - t0) * 1e3
    return _resample_40_to_8(traj_world), ms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--logs-dir",
        default="/data/datasets/openscene/navsim_logs/mini",
        help="Directory containing NAVSIM .pkl logs",
    )
    parser.add_argument("--max-scenes", type=int, default=100)
    parser.add_argument(
        "--drivor-cache",
        default=None,
        help="Optional .npz exported by scripts/export_drivor_priors.py",
    )
    parser.add_argument(
        "--map-sdf-cache",
        default=None,
        help="Optional .npz exported by scripts/export_navsim_map_sdf.py",
    )
    parser.add_argument(
        "--incumbent-arbitration",
        action="store_true",
        help="Enable safety-first incumbent arbitration for OT-MPC",
    )
    parser.add_argument(
        "--arbitration-margin",
        type=float,
        default=5.0,
        help="Required cost improvement over safe incumbent (use 'inf' for safety-only override)",
    )
    parser.add_argument(
        "--dump-trajs",
        default=None,
        help="Optional .npz path to save planned world trajectories for official map DAC scoring",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    drivor_map = load_drivor_cache(args.drivor_cache) if args.drivor_cache else None
    if args.map_sdf_cache:
        sdf_map, sdf_origin, sdf_res = load_map_sdf_cache(args.map_sdf_cache)
    else:
        sdf_map, sdf_origin, sdf_res = None, None, 0.5
    scenes = load_navsim_scenes(
        args.logs_dir,
        max_scenes=args.max_scenes,
        target_frame_tokens=set(drivor_map.keys()) if drivor_map is not None else None,
    )
    if not scenes:
        raise RuntimeError(f"No matching NAVSIM scenes found in {args.logs_dir}")
    prior_label = "DrivoR" if drivor_map is not None else "CV"
    print(f"Loaded {len(scenes)} real NAVSIM scenes from {args.logs_dir} (prior={prior_label})")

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
    otmpc_adapter = NuPlanOTMPCAdapter(
        vehicle_profile="passenger", config=cfg, max_obstacles=16, seed=args.seed,
    )
    mppi_planner = MPPITruckPostProcessor(cfg)

    def get_priors(start: NavsimFrame) -> tuple[np.ndarray, np.ndarray]:
        if drivor_map is not None:
            return drivor_local_to_world_priors(drivor_map[start.token], start)
        return build_causal_priors_world(start)

    # Warm JIT on scene 0 so reported latency excludes XLA compilation.
    s0, _ = scenes[0]
    p0, rt0 = get_priors(s0)
    o0 = _extract_obstacles_world(s0)
    g0 = sdf_map.get(s0.token) if sdf_map is not None else None
    otmpc_adapter.plan_world_frame(
        s0.x, s0.y, s0.yaw, s0.speed, p0, rt0, o0,
        ego_accel=s0.accel,
        lane_y_bounds_local=(-CORRIDOR_HALF_WIDTH, CORRIDOR_HALF_WIDTH),
        map_sdf_grid=g0,
        map_sdf_origin=sdf_origin,
        map_sdf_res=sdf_res,
        incumbent_arbitration=args.incumbent_arbitration,
        arbitration_margin=args.arbitration_margin,
    )
    run_mppi_one_scene(
        mppi_planner, s0, p0, rt0, o0, jax.random.key(args.seed),
        map_sdf_grid=g0, map_sdf_origin=sdf_origin, map_sdf_res=sdf_res,
    )

    raw_name = f"{prior_label}-Raw"
    mppi_name = f"{prior_label}+MPPI"
    ot_name = f"{prior_label}+OT-MPC"
    names = (raw_name, mppi_name, ot_name)
    agg: dict[str, list[dict[str, float]]] = {k: [] for k in names}
    times: dict[str, list[float]] = {k: [] for k in names}
    dumped: dict[str, list[np.ndarray]] = {k: [] for k in names}
    dumped_tokens: list[str] = []
    override_count = 0

    for idx, (start, future) in enumerate(scenes):
        priors_world, rel_t = get_priors(start)
        obs_world = _extract_obstacles_world(start)
        g_cur = sdf_map.get(start.token) if sdf_map is not None else None
        dumped_tokens.append(start.token)

        # 1. Raw top-1 prior
        t0 = time.perf_counter()
        raw_traj = priors_world[0]
        times[raw_name].append((time.perf_counter() - t0) * 1e3)
        agg[raw_name].append(score_pdm(raw_traj, start, future))
        dumped[raw_name].append(raw_traj.astype(np.float32))

        # 2. MPPI post-processing
        mppi_traj, mppi_ms = run_mppi_one_scene(
            mppi_planner, start, priors_world, rel_t, obs_world,
            jax.random.key(args.seed + idx),
            map_sdf_grid=g_cur, map_sdf_origin=sdf_origin, map_sdf_res=sdf_res,
        )
        times[mppi_name].append(mppi_ms)
        agg[mppi_name].append(score_pdm(mppi_traj, start, future))
        dumped[mppi_name].append(mppi_traj.astype(np.float32))

        # 3. OT-MPC (SCD) post-processing
        otmpc_adapter.reset()
        res = otmpc_adapter.plan_world_frame(
            start.x, start.y, start.yaw, start.speed,
            priors_world, rel_t, obs_world,
            ego_accel=start.accel,
            lane_y_bounds_local=(-CORRIDOR_HALF_WIDTH, CORRIDOR_HALF_WIDTH),
            map_sdf_grid=g_cur,
            map_sdf_origin=sdf_origin,
            map_sdf_res=sdf_res,
            incumbent_arbitration=args.incumbent_arbitration,
            arbitration_margin=args.arbitration_margin,
        )
        if res.overrode_incumbent:
            override_count += 1
        times[ot_name].append(res.infer_ms)
        ot_traj = _resample_40_to_8(res.trajectory_world)
        agg[ot_name].append(score_pdm(ot_traj, start, future))
        dumped[ot_name].append(ot_traj.astype(np.float32))

    if args.incumbent_arbitration:
        print(f"OT-MPC overrode incumbent on {override_count}/{len(scenes)} scenes")

    if args.dump_trajs:
        dump_path = Path(args.dump_trajs)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "frame_tokens": np.asarray(dumped_tokens),
            "planner_names": np.asarray(names),
        }
        for name in names:
            payload[f"traj__{name}"] = np.stack(dumped[name], axis=0)
            payload[f"ms__{name}"] = np.asarray(times[name], dtype=np.float32)
        np.savez_compressed(dump_path, **payload)
        print(f"Saved planned trajectories to {dump_path}")

    header = (
        f"{'planner':<14} {'scenes':>6} {'PDM':>7} {'NC':>7} {'DAC':>7} "
        f"{'TTC':>7} {'Comf':>7} {'EP':>7} {'ms/sc':>8}"
    )
    print()
    print(header)
    print("-" * len(header))
    for name in names:
        rows = agg[name]
        n = len(rows)
        means = {
            k: sum(r[k] for r in rows) / n
            for k in ("pdm", "nc", "dac", "ttc", "comfort", "ep")
        }
        med_ms = float(np.median(times[name]))
        print(
            f"{name:<14} {n:>6d} {means['pdm']:>7.4f} {means['nc']:>7.4f} "
            f"{means['dac']:>7.4f} {means['ttc']:>7.4f} {means['comfort']:>7.4f} "
            f"{means['ep']:>7.4f} {med_ms:>8.1f}"
        )
    print()


if __name__ == "__main__":
    main()

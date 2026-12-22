"""Score dumped NAVSIM trajectories with official nuPlan HD map DRIVABLE_AREA polygons.

Runs under the host ``navsim`` conda environment (which has ``shapely`` and
``nuplan-devkit`` installed) against real nuPlan ``.gpkg`` maps::

    NUPLAN_MAPS_ROOT=/data/datasets/nuplan/maps \
      /home/xfyai/miniforge3/envs/navsim/bin/python scripts/score_navsim_official_dac.py \
      --trajs results/navsim_drivor_eval_trajs.npz \
      --logs-dir /data/datasets/openscene/navsim_logs/mini

Computes exact 2D OBB SAT ``NC`` & ``TTC``, official nuPlan ``DRIVABLE_AREA``
polygon ``DAC``, ``Comfort``, ``EP``, composite ``PDM``, and paired win/loss/tie
statistics between planners.
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

os.environ.setdefault("NUPLAN_MAPS_ROOT", "/data/datasets/nuplan/maps")

from nuplan.common.actor_state.state_representation import Point2D  # noqa: E402
from nuplan.common.maps.abstract_map import SemanticMapLayer  # noqa: E402
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api  # noqa: E402

NAVSIM_DT = 0.5
NAVSIM_STEPS = 8
EGO_LENGTH = 5.176
EGO_WIDTH = 2.297
TTC_THRESHOLD_S = 1.0
A_MAX_COMFORT = 4.0
JERK_MAX_COMFORT = 4.0


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    length: float
    width: float


@dataclass(frozen=True)
class Frame:
    token: str
    map_name: str
    x: float
    y: float
    yaw: float
    speed: float
    boxes: tuple[Box, ...]


def _quat_wxyz_to_yaw(q: np.ndarray) -> float:
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _rot_to_yaw(rot: np.ndarray) -> float:
    return math.atan2(float(rot[1, 0]), float(rot[0, 0]))


def _parse_frame(raw: dict) -> Frame:
    e2g = np.asarray(raw["ego2global"], dtype=np.float64)
    l2e = np.asarray(raw["lidar2ego"], dtype=np.float64)
    l2g = e2g @ l2e
    l2g_rot = l2g[:3, :3]
    l2g_yaw = _rot_to_yaw(l2g_rot)

    ego_x, ego_y = float(e2g[0, 3]), float(e2g[1, 3])
    if "ego2global_rotation" in raw:
        ego_yaw = _quat_wxyz_to_yaw(np.asarray(raw["ego2global_rotation"], dtype=np.float64))
    else:
        ego_yaw = _rot_to_yaw(e2g[:3, :3])

    dyn = np.asarray(raw.get("ego_dynamic_state", [0.0, 0.0]), dtype=np.float64)
    speed = float(math.hypot(dyn[0], dyn[1]))

    anns = raw.get("anns", {}) or {}
    gt_boxes = np.asarray(anns.get("gt_boxes", np.zeros((0, 7))), dtype=np.float64)
    gt_vel = np.asarray(anns.get("gt_velocity_3d", np.zeros((0, 3))), dtype=np.float64)

    boxes: list[Box] = []
    for i in range(gt_boxes.shape[0]):
        b = gt_boxes[i]
        p_g = l2g @ np.array([b[0], b[1], b[2], 1.0], dtype=np.float64)
        if math.hypot(p_g[0] - ego_x, p_g[1] - ego_y) > 70.0:
            continue
        v_l = gt_vel[i] if i < gt_vel.shape[0] else np.zeros(3, dtype=np.float64)
        v_g = l2g_rot @ np.nan_to_num(v_l, nan=0.0)
        boxes.append(
            Box(
                x=float(p_g[0]),
                y=float(p_g[1]),
                yaw=float((b[6] + l2g_yaw + math.pi) % (2.0 * math.pi) - math.pi),
                vx=float(v_g[0]),
                vy=float(v_g[1]),
                length=float(max(b[3], 0.3)),
                width=float(max(b[4], 0.3)),
            )
        )

    map_name = str(raw.get("map_location", ""))
    return Frame(
        token=str(raw.get("token", "")),
        map_name=map_name,
        x=ego_x,
        y=ego_y,
        yaw=ego_yaw,
        speed=speed,
        boxes=tuple(boxes),
    )


def _load_frames_by_token(
    logs_dir: str | Path,
    target_tokens: set[str],
) -> dict[str, tuple[Frame, list[Frame]]]:
    root = Path(logs_dir)
    found: dict[str, tuple[Frame, list[Frame]]] = {}
    for pkl_path in sorted(root.rglob("*.pkl")):
        if len(found) >= len(target_tokens):
            break
        with pkl_path.open("rb") as f:
            raw_frames = pickle.load(f)
        if not isinstance(raw_frames, list):
            continue
        by_scene: dict[str, list[dict]] = {}
        for rf in raw_frames:
            by_scene.setdefault(str(rf.get("scene_token", "")), []).append(rf)
        for flist in by_scene.values():
            flist.sort(key=lambda r: int(r.get("frame_idx", 0)))
            for i, rf in enumerate(flist):
                ftok = str(rf.get("token", ""))
                if ftok in target_tokens and i + NAVSIM_STEPS < len(flist):
                    found[ftok] = (
                        _parse_frame(rf),
                        [_parse_frame(flist[i + 1 + k]) for k in range(NAVSIM_STEPS)],
                    )
    return found


def _obb_extent(ax: float, ay: float, yaw: float, length: float, width: float) -> float:
    ux, uy = math.cos(yaw), math.sin(yaw)
    return 0.5 * (length * abs(ax * ux + ay * uy) + width * abs(-ax * uy + ay * ux))


def _obb_gap(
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


def _query_drivable_union(map_apis: dict, map_name: str, x: float, y: float):
    if not map_name:
        return None
    if map_name not in map_apis:
        maps_root = os.environ["NUPLAN_MAPS_ROOT"]
        map_apis[map_name] = get_maps_api(maps_root, "nuplan-maps-v1.0", map_name)
    api = map_apis[map_name]
    layers = [
        SemanticMapLayer.ROADBLOCK,
        SemanticMapLayer.ROADBLOCK_CONNECTOR,
        SemanticMapLayer.CARPARK_AREA,
    ]
    prox = api.get_proximal_map_objects(Point2D(x, y), 80.0, layers)
    polys = [o.polygon for layer in layers for o in prox.get(layer, [])]
    if not polys:
        return None
    return unary_union(polys)


def score_official(
    traj_8: np.ndarray,
    start: Frame,
    future: list[Frame],
    drivable_poly,
) -> dict[str, float]:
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
            gap, ex, ey, sign = _obb_gap(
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

    # Official nuPlan HD map DRIVABLE_AREA polygon DAC
    if drivable_poly is not None:
        dac = 1.0
        for k in range(NAVSIM_STEPS):
            if not drivable_poly.covers(Point(float(traj_8[k, 0]), float(traj_8[k, 1]))):
                dac = 0.0
                break
    else:
        dac = 1.0

    d_plan = math.hypot(float(traj_8[-1, 0]) - start.x, float(traj_8[-1, 1]) - start.y)
    d_human = math.hypot(future[-1].x - start.x, future[-1].y - start.y)
    ep = max(0.0, min(1.0, d_plan / max(d_human, 1.0)))

    speeds = np.concatenate([[start.speed], traj_8[:, 3]])
    accels = np.diff(speeds) / NAVSIM_DT
    jerks = np.diff(accels) / NAVSIM_DT
    comfort = (
        1.0
        if (np.all(np.abs(accels) <= A_MAX_COMFORT) and np.all(np.abs(jerks) <= JERK_MAX_COMFORT))
        else 0.0
    )
    pdm = (5.0 * nc + 5.0 * dac + 2.0 * ttc_ok + 2.0 * comfort + ep) / 15.0
    return {"nc": nc, "dac": dac, "ttc": ttc_ok, "comfort": comfort, "ep": ep, "pdm": pdm}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajs", required=True)
    parser.add_argument("--logs-dir", default="/data/datasets/openscene/navsim_logs/mini")
    args = parser.parse_args()

    data = np.load(args.trajs, allow_pickle=False)
    tokens = [str(t) for t in data["frame_tokens"]]
    names = [str(n) for n in data["planner_names"]]

    frames_map = _load_frames_by_token(args.logs_dir, set(tokens))
    map_apis: dict = {}
    drivable_cache: dict[str, object] = {}

    map_hits = 0
    scores: dict[str, list[dict[str, float]]] = {n: [] for n in names}

    for idx, tok in enumerate(tokens):
        start, future = frames_map[tok]
        if tok not in drivable_cache:
            drivable_cache[tok] = _query_drivable_union(map_apis, start.map_name, start.x, start.y)
        poly = drivable_cache[tok]
        if poly is not None:
            map_hits += 1
        for name in names:
            traj_8 = data[f"traj__{name}"][idx]
            scores[name].append(score_official(traj_8, start, future, poly))

    print(
        f"\nOfficial nuPlan HD Map DRIVABLE_AREA PDM Evaluation "
        f"(scenes={len(tokens)}, map_coverage={100.0 * map_hits / max(len(tokens), 1):.1f}%)"
    )
    header = (
        f"{'planner':<14} {'scenes':>6} {'PDM':>7} {'NC':>7} {'DAC':>7} "
        f"{'TTC':>7} {'Comf':>7} {'EP':>7} {'ms/sc':>8}"
    )
    print(header)
    print("-" * len(header))
    for name in names:
        rows = scores[name]
        n = len(rows)
        means = {
            k: sum(r[k] for r in rows) / n
            for k in ("pdm", "nc", "dac", "ttc", "comfort", "ep")
        }
        med_ms = float(np.median(data[f"ms__{name}"]))
        print(
            f"{name:<14} {n:>6d} {means['pdm']:>7.4f} {means['nc']:>7.4f} "
            f"{means['dac']:>7.4f} {means['ttc']:>7.4f} {means['comfort']:>7.4f} "
            f"{means['ep']:>7.4f} {med_ms:>8.1f}"
        )

    # Paired win/loss/tie of OT-MPC vs Raw and vs MPPI
    if len(names) >= 3:
        raw_n, mppi_n, ot_n = names[0], names[1], names[2]
        for base_n in (raw_n, mppi_n):
            wins = sum(
                1 for a, b in zip(scores[ot_n], scores[base_n])
                if a["pdm"] > b["pdm"] + 1e-6
            )
            losses = sum(
                1 for a, b in zip(scores[ot_n], scores[base_n])
                if a["pdm"] < b["pdm"] - 1e-6
            )
            ties = len(tokens) - wins - losses
            print(f"Paired {ot_n} vs {base_n}: wins={wins}, losses={losses}, ties={ties}")
    print()


if __name__ == "__main__":
    main()

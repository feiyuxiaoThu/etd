"""Export Ego-Local 2D nuPlan HD map drivable-area SDF grids for NAVSIM scenes.

Strictly causal: uses ONLY the onboard nuPlan HD map polygons at ``t = 0``
(``ROADBLOCK + ROADBLOCK_CONNECTOR + CARPARK_AREA``) transformed into Ego-Local
coordinates and rasterized via ``scipy.ndimage.distance_transform_edt``.

Runs under the host ``navsim`` conda environment::

    NUPLAN_MAPS_ROOT=/data/datasets/nuplan/maps \
      /home/xfyai/miniforge3/envs/navsim/bin/python scripts/export_navsim_map_sdf.py \
      --drivor-cache results/drivor_mini_priors.npz \
      --logs-dir /data/datasets/openscene/navsim_logs/mini \
      --out results/navsim_mini_map_sdf.npz
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely import affinity
from shapely.ops import unary_union
from shapely.prepared import prep

os.environ.setdefault("NUPLAN_MAPS_ROOT", "/data/datasets/nuplan/maps")

from nuplan.common.actor_state.state_representation import Point2D  # noqa: E402
from nuplan.common.maps.abstract_map import SemanticMapLayer  # noqa: E402
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api  # noqa: E402


def _quat_wxyz_to_yaw(q: np.ndarray) -> float:
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _rot_to_yaw(rot: np.ndarray) -> float:
    return math.atan2(float(rot[1, 0]), float(rot[0, 0]))


def _rasterize_ego_local_sdf(
    poly_world,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    x_min: float = -10.0,
    x_max: float = 55.0,
    y_min: float = -22.0,
    y_max: float = 22.0,
    res: float = 0.5,
) -> np.ndarray:
    """Rasterize world drivable polygon into Ego-Local signed distance grid (Nx, Ny)."""
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1

    if poly_world is None or poly_world.is_empty:
        return np.full((nx, ny), 10.0, dtype=np.float32)

    # Transform polygon into Ego-Local coordinates once.
    shifted = affinity.translate(poly_world, xoff=-ego_x, yoff=-ego_y)
    local_poly = affinity.rotate(shifted, -ego_yaw, origin=(0.0, 0.0), use_radians=True)
    prepared = prep(local_poly)

    xs = x_min + np.arange(nx, dtype=np.float64) * res
    ys = y_min + np.arange(ny, dtype=np.float64) * res

    # Fast vectorized containment when shapely >= 2.0, fallback to prepared.covers.
    try:
        from shapely import contains_xy

        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        inside = contains_xy(local_poly, xx, yy)
    except ImportError:
        from shapely.geometry import Point

        inside = np.zeros((nx, ny), dtype=bool)
        for ix, xv in enumerate(xs):
            for iy, yv in enumerate(ys):
                inside[ix, iy] = prepared.covers(Point(xv, yv))

    dist_in = distance_transform_edt(inside) * res
    dist_out = distance_transform_edt(~inside) * res
    sdf = np.where(inside, dist_in, -dist_out).astype(np.float32)
    return sdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drivor-cache", required=True)
    parser.add_argument("--logs-dir", default="/data/datasets/openscene/navsim_logs/mini")
    parser.add_argument("--out", default="results/navsim_mini_map_sdf.npz")
    parser.add_argument("--res", type=float, default=0.5)
    args = parser.parse_args()

    cache = np.load(args.drivor_cache, allow_pickle=False)
    target_tokens = {str(t) for t in cache["frame_tokens"]}

    root = Path(args.logs_dir)
    frame_meta: dict[str, tuple[str, float, float, float]] = {}
    for pkl_path in sorted(root.rglob("*.pkl")):
        if len(frame_meta) >= len(target_tokens):
            break
        with pkl_path.open("rb") as f:
            raw_frames = pickle.load(f)
        if not isinstance(raw_frames, list):
            continue
        for rf in raw_frames:
            ftok = str(rf.get("token", ""))
            if ftok in target_tokens and ftok not in frame_meta:
                e2g = np.asarray(rf["ego2global"], dtype=np.float64)
                ego_x, ego_y = float(e2g[0, 3]), float(e2g[1, 3])
                if "ego2global_rotation" in rf:
                    ego_yaw = _quat_wxyz_to_yaw(
                        np.asarray(rf["ego2global_rotation"], dtype=np.float64)
                    )
                else:
                    ego_yaw = _rot_to_yaw(e2g[:3, :3])
                frame_meta[ftok] = (str(rf.get("map_location", "")), ego_x, ego_y, ego_yaw)

    x_min, x_max, y_min, y_max = -10.0, 55.0, -22.0, 22.0
    layers = [
        SemanticMapLayer.ROADBLOCK,
        SemanticMapLayer.ROADBLOCK_CONNECTOR,
        SemanticMapLayer.CARPARK_AREA,
    ]
    map_apis: dict = {}
    tokens_out: list[str] = []
    grids_out: list[np.ndarray] = []

    t0 = time.perf_counter()
    for idx, (ftok, (map_name, ex, ey, eyaw)) in enumerate(sorted(frame_meta.items())):
        poly = None
        if map_name:
            if map_name not in map_apis:
                map_apis[map_name] = get_maps_api(
                    os.environ["NUPLAN_MAPS_ROOT"], "nuplan-maps-v1.0", map_name,
                )
            prox = map_apis[map_name].get_proximal_map_objects(Point2D(ex, ey), 75.0, layers)
            polys = [o.polygon for layer in layers for o in prox.get(layer, [])]
            if polys:
                poly = unary_union(polys)

        sdf = _rasterize_ego_local_sdf(
            poly, ex, ey, eyaw, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, res=args.res,
        )
        tokens_out.append(ftok)
        grids_out.append(sdf)
        if (idx + 1) % 25 == 0 or (idx + 1) == len(frame_meta):
            print(f"  [{idx + 1}/{len(frame_meta)}] elapsed={time.perf_counter() - t0:.1f}s")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        frame_tokens=np.asarray(tokens_out),
        sdf_grids=np.stack(grids_out, axis=0),
        origin=np.array([x_min, y_min], dtype=np.float32),
        res=np.float32(args.res),
    )
    print(f"Saved {len(tokens_out)} Ego-Local map SDF grids ({grids_out[0].shape}) to {out_path}")


if __name__ == "__main__":
    main()

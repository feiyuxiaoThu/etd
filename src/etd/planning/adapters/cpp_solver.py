"""Thin Python ``ctypes`` bridge to the compiled C++17 + CUDA ``libotmpc.so``.

Allows Python nuPlan / NAVSIM / HR PRR evaluation harnesses to invoke the
~3 ms GPU C++17+CUDA OT-MPC solver directly with zero PyTorch/JAX overhead.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np


class _OtMpcConfigC(ctypes.Structure):
    _fields_ = [
        ("is_truck", ctypes.c_int32),
        ("n_particles", ctypes.c_int32),
        ("n_proposals", ctypes.c_int32),
        ("n_iterations", ctypes.c_int32),
        ("beta", ctypes.c_float),
        ("epsilon", ctypes.c_float),
        ("eta", ctypes.c_float),
        ("sigma", ctypes.c_float),
        ("global_ratio", ctypes.c_float),
        ("global_sigma", ctypes.c_float),
        ("sinkhorn_iterations", ctypes.c_int32),
        ("seed", ctypes.c_uint32),
    ]


class _OtMpcPlanOutputC(ctypes.Structure):
    _fields_ = [
        ("horizon", ctypes.c_int32),
        ("mrm_triggered", ctypes.c_int32),
        ("filtered_self_obstacles", ctypes.c_int32),
        ("best_cost", ctypes.c_float),
        ("elapsed_ms", ctypes.c_float),
    ]


def _default_lib_path() -> Path:
    return Path(__file__).resolve().parents[4] / "cpp" / "build" / "libotmpc.so"


class CppOTMPCSolver:
    """Python wrapper over C++17 + CUDA ``libotmpc.so`` (HR truck & nuPlan modes)."""

    def __init__(
        self,
        *,
        is_truck: bool = True,
        yaml_path: str | Path | None = None,
        n_particles: int = 12,
        n_proposals: int = 128,
        n_iterations: int = 4,
        seed: int = 0,
        lib_path: str | Path | None = None,
    ) -> None:
        so_path = Path(lib_path) if lib_path is not None else _default_lib_path()
        if not so_path.exists():
            raise FileNotFoundError(
                f"libotmpc.so not found at {so_path}. Build cpp/ first with CMake."
            )
        self._lib = ctypes.CDLL(str(so_path))
        self._bind_signatures()

        cfg = _OtMpcConfigC(
            is_truck=1 if is_truck else 0,
            n_particles=n_particles,
            n_proposals=n_proposals,
            n_iterations=n_iterations,
            beta=0.15,
            epsilon=0.05,
            eta=0.5,
            sigma=0.25,
            global_ratio=0.2,
            global_sigma=0.45,
            sinkhorn_iterations=30,
            seed=seed,
        )
        if yaml_path is not None:
            self._handle = self._lib.otmpc_create_from_yaml(
                str(yaml_path).encode("utf-8"), ctypes.byref(cfg),
            )
        else:
            self._handle = self._lib.otmpc_create(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError("Failed to initialize C++ TruckOTMPCSolver")

    def _bind_signatures(self) -> None:
        c_fp = ctypes.POINTER(ctypes.c_float)
        self._lib.otmpc_create.argtypes = [ctypes.POINTER(_OtMpcConfigC)]
        self._lib.otmpc_create.restype = ctypes.c_void_p
        self._lib.otmpc_create_from_yaml.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(_OtMpcConfigC),
        ]
        self._lib.otmpc_create_from_yaml.restype = ctypes.c_void_p
        self._lib.otmpc_destroy.argtypes = [ctypes.c_void_p]
        self._lib.otmpc_destroy.restype = None
        self._lib.otmpc_plan.argtypes = [
            ctypes.c_void_p,
            c_fp, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            c_fp, ctypes.c_int32,
            c_fp, c_fp, ctypes.c_int32, ctypes.c_int32,
            c_fp, ctypes.c_int32, ctypes.c_float,
            c_fp, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int32,
            c_fp, ctypes.POINTER(_OtMpcPlanOutputC),
        ]
        self._lib.otmpc_plan.restype = ctypes.c_int32

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.otmpc_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def plan(
        self,
        ego7: np.ndarray,
        cruise_speed: float,
        obstacles: np.ndarray | None = None,
        e2e_waypoints: np.ndarray | None = None,
        e2e_rel_times: np.ndarray | None = None,
        centerline_segments: np.ndarray | None = None,
        external_sdf: np.ndarray | None = None,
        sdf_origin: tuple[float, float] = (-24.0, -24.0),
        sdf_res: float = 0.5,
        lane_y_bounds: tuple[float, float] = (-5.625, 5.625),
        lane_half_width: float = 3.25,
        filter_self_obs: bool = True,
    ) -> tuple[np.ndarray, dict[str, float | int | bool]]:
        """Run one GPU planning cycle and return ``(traj (H, 8), meta)``."""
        c_fp = ctypes.POINTER(ctypes.c_float)
        ego_arr = np.ascontiguousarray(ego7, dtype=np.float32)

        obs_ptr = None
        n_obs = 0
        if obstacles is not None and len(obstacles) > 0:
            obs_arr = np.ascontiguousarray(obstacles, dtype=np.float32)
            obs_ptr = obs_arr.ctypes.data_as(c_fp)
            n_obs = obs_arr.shape[0]

        e2e_ptr = None
        rt_ptr = None
        n_modes = 0
        n_pts = 0
        if e2e_waypoints is not None and e2e_rel_times is not None and e2e_waypoints.size > 0:
            e2e_arr = np.ascontiguousarray(e2e_waypoints, dtype=np.float32)
            if e2e_arr.ndim == 2:
                e2e_arr = e2e_arr[None, :, :]
            rt_arr = np.ascontiguousarray(e2e_rel_times, dtype=np.float32)
            e2e_ptr = e2e_arr.ctypes.data_as(c_fp)
            rt_ptr = rt_arr.ctypes.data_as(c_fp)
            n_modes, n_pts = e2e_arr.shape[0], e2e_arr.shape[1]

        segs_ptr = None
        n_segs = 0
        if centerline_segments is not None and len(centerline_segments) > 0:
            segs_arr = np.ascontiguousarray(centerline_segments, dtype=np.float32)
            segs_ptr = segs_arr.ctypes.data_as(c_fp)
            n_segs = segs_arr.shape[0]

        sdf_ptr = None
        sdf_nx = 0
        sdf_ny = 0
        if external_sdf is not None and external_sdf.size > 0:
            sdf_arr = np.ascontiguousarray(external_sdf, dtype=np.float32)
            sdf_ptr = sdf_arr.ctypes.data_as(c_fp)
            sdf_nx, sdf_ny = sdf_arr.shape[0], sdf_arr.shape[1]

        traj_out = np.empty((40, 8), dtype=np.float32)
        meta = _OtMpcPlanOutputC()
        rc = self._lib.otmpc_plan(
            self._handle,
            ego_arr.ctypes.data_as(c_fp),
            float(cruise_speed),
            float(lane_y_bounds[0]),
            float(lane_y_bounds[1]),
            obs_ptr, n_obs,
            e2e_ptr, rt_ptr, n_modes, n_pts,
            segs_ptr, n_segs, float(lane_half_width),
            sdf_ptr, sdf_nx, sdf_ny,
            float(sdf_origin[0]), float(sdf_origin[1]), float(sdf_res),
            1 if filter_self_obs else 0,
            traj_out.ctypes.data_as(c_fp),
            ctypes.byref(meta),
        )
        if rc != 0:
            raise RuntimeError(f"otmpc_plan failed with code {rc}")
        return traj_out[: meta.horizon], {
            "mrm_triggered": bool(meta.mrm_triggered),
            "filtered_self_obstacles": int(meta.filtered_self_obstacles),
            "best_cost": float(meta.best_cost),
            "elapsed_ms": float(meta.elapsed_ms),
        }

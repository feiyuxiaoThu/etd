"""2D World / ENU <-> Ego-Local rigid frame transforms for planner adapters."""

from __future__ import annotations

import math

import numpy as np


def wrap_angle_np(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) into ``(-pi, pi]``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def points_world_to_ego(
    xy_world: np.ndarray,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
) -> np.ndarray:
    """Transform 2D points ``(..., 2)`` from World/ENU into Ego-Local frame."""
    pts = np.asarray(xy_world, dtype=np.float64)
    dx = pts[..., 0] - ego_x
    dy = pts[..., 1] - ego_y
    c = math.cos(-ego_yaw)
    s = math.sin(-ego_yaw)
    lx = c * dx - s * dy
    ly = s * dx + c * dy
    return np.stack([lx, ly], axis=-1).astype(np.float32)


def vec_world_to_ego(
    vxy_world: np.ndarray,
    ego_yaw: float,
) -> np.ndarray:
    """Rotate 2D velocity vectors ``(..., 2)`` from World/ENU into Ego-Local frame."""
    vel = np.asarray(vxy_world, dtype=np.float64)
    c = math.cos(-ego_yaw)
    s = math.sin(-ego_yaw)
    vx = c * vel[..., 0] - s * vel[..., 1]
    vy = s * vel[..., 0] + c * vel[..., 1]
    return np.stack([vx, vy], axis=-1).astype(np.float32)


def trajectory_world_to_ego(
    traj_world: np.ndarray,   # (..., T, 4) -> [x, y, yaw, speed]
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
) -> np.ndarray:              # (..., T, 4)
    """Transform trajectory ``(..., T, 4)`` from World/ENU to Ego-Local frame."""
    arr = np.asarray(traj_world, dtype=np.float64)
    xy_local = points_world_to_ego(arr[..., :2], ego_x, ego_y, ego_yaw)
    yaw_local = wrap_angle_np(arr[..., 2] - ego_yaw).astype(np.float32)
    speed = arr[..., 3].astype(np.float32)
    return np.concatenate(
        [xy_local, yaw_local[..., None], speed[..., None]],
        axis=-1,
    )


def trajectory_ego_to_world(
    traj_ego: np.ndarray,     # (..., T, 4) -> [x, y, yaw, speed]
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
) -> np.ndarray:              # (..., T, 4)
    """Transform trajectory ``(..., T, 4)`` from Ego-Local to World/ENU frame."""
    arr = np.asarray(traj_ego, dtype=np.float64)
    c = math.cos(ego_yaw)
    s = math.sin(ego_yaw)
    wx = ego_x + c * arr[..., 0] - s * arr[..., 1]
    wy = ego_y + s * arr[..., 0] + c * arr[..., 1]
    wyaw = wrap_angle_np(ego_yaw + arr[..., 2])
    return np.stack([wx, wy, wyaw, arr[..., 3]], axis=-1).astype(np.float32)


__all__ = [
    "points_world_to_ego",
    "trajectory_ego_to_world",
    "trajectory_world_to_ego",
    "vec_world_to_ego",
    "wrap_angle_np",
]

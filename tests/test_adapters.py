"""Tests for HR planning_rollout_runner SUT decorator and nuPlan + PlanTF adapter."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from etd.planning.adapters import (
    NuPlanOTMPCAdapter,
    OTMPCTrailerPostProcessSUT,
    trajectory_ego_to_world,
    trajectory_world_to_ego,
)
from etd.planning.scd import SCDConfig
from etd.planning.truck import TruckPlannerConfig

FAST_CFG = TruckPlannerConfig(
    horizon=30,
    n_knots=6,
    scd=SCDConfig(
        n_particles=10,
        n_proposals=64,
        n_iterations=3,
        beta=0.15,
        epsilon=0.05,
        eta=0.5,
    ),
)


# ---------------------------------------------------------------------------
# Rigid frame transforms
# ---------------------------------------------------------------------------


def test_world_ego_trajectory_round_trip():
    """World -> Ego-Local -> World preserves coordinates, yaw, and speed."""
    ego_x, ego_y, ego_yaw = 120.5, -45.2, 1.37
    t = np.linspace(0.5, 4.0, 8, dtype=np.float32)
    traj_w = np.stack([
        ego_x + 10.0 * t * math.cos(ego_yaw) - 0.5 * t * math.sin(ego_yaw),
        ego_y + 10.0 * t * math.sin(ego_yaw) + 0.5 * t * math.cos(ego_yaw),
        np.full_like(t, ego_yaw + 0.15),
        np.full_like(t, 10.0),
    ], axis=-1)

    traj_e = trajectory_world_to_ego(traj_w, ego_x, ego_y, ego_yaw)
    traj_back = trajectory_ego_to_world(traj_e, ego_x, ego_y, ego_yaw)

    assert np.allclose(traj_back[:, :2], traj_w[:, :2], atol=1e-4)
    assert np.allclose(traj_back[:, 2], traj_w[:, 2], atol=1e-5)
    assert np.allclose(traj_back[:, 3], traj_w[:, 3], atol=1e-5)


# ---------------------------------------------------------------------------
# HR planning_rollout_runner BasePlannerSUT decorator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MockEgoState:
    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    steer_rad: float = 0.0
    accel_mps2: float = 0.0
    trailer_yaw_rad: float | None = None


@dataclass(frozen=True)
class _MockObs:
    step_index: int
    timestamp_s: float
    ego_state: _MockEgoState
    agents_pose: np.ndarray
    agents_vel: np.ndarray
    agents_size: np.ndarray
    agents_valid_mask: np.ndarray


@dataclass(frozen=True)
class _MockPlannedTrajectory:
    points_enu: np.ndarray
    rel_times_s: np.ndarray
    valid_mask: np.ndarray
    infer_ms: float = 1.0
    diagnostics: dict[str, Any] = field(default_factory=dict)


class _MockFlowDriveSUT:
    """Mock 8x0.5s tractor-only FlowDrive Guard SUT driving straight into a hazard."""

    model_tag = "flowdrive_guard_mock"
    model_sha256 = "abc123"
    includes_trailer_path_optimizer = False

    def reset(self, scenario_metadata=None) -> None:
        _ = scenario_metadata

    def step(self, obs: _MockObs) -> _MockPlannedTrajectory:
        es = obs.ego_state
        rel_t = np.array([0.5 * (i + 1) for i in range(8)], dtype=np.float32)
        c, s = math.cos(es.yaw_rad), math.sin(es.yaw_rad)
        pts = np.stack([
            es.x + es.speed_mps * rel_t * c,
            es.y + es.speed_mps * rel_t * s,
            np.full_like(rel_t, es.yaw_rad),
            np.full_like(rel_t, es.speed_mps),
        ], axis=-1).astype(np.float32)
        return _MockPlannedTrajectory(
            points_enu=pts,
            rel_times_s=rel_t,
            valid_mask=np.ones((8,), dtype=bool),
        )


def test_prr_sut_decorator_refines_flowdrive_trajectory_in_enu():
    """OTMPCTrailerPostProcessSUT wraps FlowDrive and outputs safe ENU trajectory."""
    ego_x, ego_y, ego_yaw, speed = 50.0, 20.0, 0.7, 10.0
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)

    # Stopped obstacle 26m dead ahead along ego heading in ENU.
    obs_x = ego_x + 26.0 * c
    obs_y = ego_y + 26.0 * s
    obs = _MockObs(
        step_index=0,
        timestamp_s=0.0,
        ego_state=_MockEgoState(
            x=ego_x, y=ego_y, yaw_rad=ego_yaw, speed_mps=speed, trailer_yaw_rad=ego_yaw,
        ),
        agents_pose=np.array([[obs_x, obs_y, ego_yaw]], dtype=np.float32),
        agents_vel=np.array([[0.0, 0.0]], dtype=np.float32),
        agents_size=np.array([[2.6, 2.2]], dtype=np.float32),
        agents_valid_mask=np.array([True], dtype=bool),
    )

    sut = OTMPCTrailerPostProcessSUT(_MockFlowDriveSUT(), config=FAST_CFG, seed=0)
    assert sut.includes_trailer_path_optimizer is True
    assert sut.model_tag == "flowdrive_guard_mock_otmpc_trailer"

    sut.reset()
    refined = sut.step(obs)

    assert isinstance(refined, _MockPlannedTrajectory)
    assert refined.points_enu.shape == (FAST_CFG.horizon, 4)
    assert np.all(refined.valid_mask)
    assert refined.diagnostics["otmpc_is_safe"] is True
    # Refined trajectory must clear the obstacle center by > 2.5 m (unlike raw straight line).
    dists = np.linalg.norm(
        refined.points_enu[:, :2] - np.array([obs_x, obs_y], dtype=np.float32),
        axis=-1,
    )
    assert float(np.min(dists)) > 2.5


# ---------------------------------------------------------------------------
# nuPlan + PlanTF adapter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile", ["passenger", "articulated_truck_49t"])
def test_nuplan_adapter_refines_multimodal_plantf_modes(profile):
    """NuPlanOTMPCAdapter refines rotated world-frame PlanTF modes cleanly."""
    ego_x, ego_y, ego_yaw, speed = -30.0, 15.0, 1.1, 10.0
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    rel_t = np.arange(1, 51, dtype=np.float32) * 0.1  # PlanTF 50x0.1s

    # 3 PlanTF modes in ego-local, then transformed to world frame.
    modes_local = []
    for lat_target in (0.0, 3.2, -3.2):
        lx = speed * rel_t
        ly = lat_target * np.clip(rel_t / 3.0, 0.0, 1.0)
        modes_local.append(
            np.stack([lx, ly, np.zeros_like(rel_t), np.full_like(rel_t, speed)], axis=-1)
        )
    modes_world = trajectory_ego_to_world(
        np.stack(modes_local, axis=0), ego_x, ego_y, ego_yaw,
    )  # (3, 50, 4)

    # World-frame obstacle 18m ahead on mode 0's path.
    obs_x = ego_x + 18.0 * c
    obs_y = ego_y + 18.0 * s
    obstacles_world = np.array([[obs_x, obs_y, 0.0, 0.0, 1.2]], dtype=np.float32)

    adapter = NuPlanOTMPCAdapter(vehicle_profile=profile, config=FAST_CFG, seed=0)
    res = adapter.plan_world_frame(
        ego_x=ego_x,
        ego_y=ego_y,
        ego_yaw=ego_yaw,
        ego_speed=speed,
        upstream_trajs_world=modes_world,
        rel_times_s=rel_t,
        obstacles_world=obstacles_world,
        trailer_yaw_world=ego_yaw,
    )

    assert res.trajectory_world.shape == (FAST_CFG.horizon, 4)
    assert np.all(np.isfinite(res.trajectory_world))
    assert res.is_safe is True
    dists = np.linalg.norm(
        res.trajectory_world[:, :2] - np.array([obs_x, obs_y], dtype=np.float32),
        axis=-1,
    )
    assert float(np.min(dists)) > 2.2

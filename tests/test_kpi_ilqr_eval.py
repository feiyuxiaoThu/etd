"""Unit tests for 72-min KPI OT-MPC vs iLQR extraction and evaluation primitives."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_hr_kpi_otmpc_vs_ilqr as ev  # noqa: E402
import extract_hr_kpi_ilqr as ex  # noqa: E402


# ---------------------------------------------------------------------------
# Coordinate transform
# ---------------------------------------------------------------------------


def test_enu_to_base_link_rotation_and_heading():
    ego = np.array([100.0, 200.0, math.pi / 2.0])
    # A point 10 m ahead in ENU (+y) and 2 m left (-x) for heading +y.
    xb, yb, yawb = ex.enu_to_base_link(
        np.array([98.0]), np.array([210.0]), np.array([math.pi / 2.0 + 0.3]), ego,
    )
    assert xb[0] == pytest.approx(10.0, abs=1e-6)
    assert yb[0] == pytest.approx(2.0, abs=1e-6)
    assert yawb[0] == pytest.approx(0.3, abs=1e-6)

    # Point behind ego must map to negative x, never to hundreds of metres.
    xb2, yb2, _ = ex.enu_to_base_link(
        np.array([100.0]), np.array([190.0]), np.array([math.pi / 2.0]), ego,
    )
    assert xb2[0] == pytest.approx(-10.0, abs=1e-6)
    assert yb2[0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Trajectory resampling
# ---------------------------------------------------------------------------


def test_resample_trajectory_anchor_and_unwrap():
    t_src = np.array([0.1, 0.5, 1.0, 2.0, 4.0, 5.0])
    # Vehicle moving at 2 m/s along +x, yaw crosses the +/-pi boundary.
    yaw = np.array([3.0, 3.1, 3.2, -3.0, -2.5, -2.0])
    pts = np.stack(
        [
            2.0 * t_src,
            np.zeros_like(t_src),
            yaw,
            np.full_like(t_src, 2.0),
            np.full_like(t_src, 0.1),
        ],
        axis=-1,
    )
    anchor = np.array([0.0, 0.0, 0.0, 2.0, 0.0])
    out = ex.resample_trajectory(t_src, pts, ex.TARGET_TIMES, anchor=anchor)
    assert out is not None
    assert out.shape == (40, 5)
    assert np.all(np.isfinite(out))
    # Linear x resampling.
    np.testing.assert_allclose(out[:, 0], 2.0 * ex.TARGET_TIMES, atol=1e-4)
    # Yaw must be continuous modulo 2*pi across the wrap (no interpolation spike).
    dyaw = np.diff(out[:, 2].astype(np.float64))
    dyaw = (dyaw + np.pi) % (2.0 * np.pi) - np.pi
    assert np.max(np.abs(dyaw)) < 0.5
    # At t=4.0 yaw is -2.5 (wrapped into (-pi, pi]).
    assert out[-1, 2] == pytest.approx(-2.5, abs=1e-4)


def test_resample_trajectory_rejects_short_or_nan():
    t_src = np.array([0.1, 0.5, 1.0])
    pts = np.zeros((3, 5), dtype=np.float64)
    assert ex.resample_trajectory(t_src, pts, ex.TARGET_TIMES, anchor=np.zeros(5)) is None

    t_ok = np.array([0.1, 5.0])
    pts_nan = np.zeros((2, 5), dtype=np.float64)
    pts_nan[0, 0] = np.nan
    assert ex.resample_trajectory(t_ok, pts_nan, ex.TARGET_TIMES, anchor=np.zeros(5)) is None


# ---------------------------------------------------------------------------
# RK4 trailer recursion
# ---------------------------------------------------------------------------


def _scalar_rk4_reference(yaw1, v, yaw2_0, v0, dt, l2, hitch_offset):
    """Independent scalar reference implementation of the robotruck RK4 ODE."""
    yaw2 = float(yaw2_0)
    out = []
    for t in range(len(yaw1)):
        y_prev = 0.0 if t == 0 else float(yaw1[t - 1])
        v_prev = float(v0) if t == 0 else float(v[t - 1])
        dth = float(ex.wrap_angle(float(yaw1[t]) - y_prev))
        omega = dth / dt
        v_avg = 0.5 * (v_prev + float(v[t]))

        def deriv(frac, th2):
            th1 = y_prev + frac * dth
            h = th1 - th2
            return (v_avg / l2) * math.sin(h) - (hitch_offset / l2) * omega * math.cos(h)

        k1 = deriv(0.0, yaw2)
        k2 = deriv(0.5, yaw2 + 0.5 * dt * k1)
        k3 = deriv(0.5, yaw2 + 0.5 * dt * k2)
        k4 = deriv(1.0, yaw2 + dt * k3)
        yaw2 = float(ex.wrap_angle(yaw2 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)))
        out.append(yaw2)
    return np.asarray(out, dtype=np.float64)


def test_trailer_rk4_straight_and_turn_match_reference():
    h = 40
    dt = 0.1
    l2 = 8.095
    hitch_offset = -0.326
    t = np.arange(1, h + 1) * dt

    # Straight: yaw1 constant 0, trailer converges toward 0 from an initial hitch.
    yaw1_s = np.zeros((1, h))
    v_s = np.full((1, h), 2.0)
    yaw2_s = ev.trailer_yaw_rk4_torch(
        torch.tensor(yaw1_s, dtype=torch.float64),
        torch.tensor(v_s, dtype=torch.float64),
        torch.tensor([-0.2], dtype=torch.float64),
        torch.tensor([2.0], dtype=torch.float64),
        dt, l2, hitch_offset,
    ).numpy()[0]
    ref_s = _scalar_rk4_reference(yaw1_s[0], v_s[0], -0.2, 2.0, dt, l2, hitch_offset)
    np.testing.assert_allclose(yaw2_s, ref_s, atol=1e-10)
    # Straight motion: |hitch| must shrink monotonically.
    hitch_s = np.abs(ex.wrap_angle(yaw1_s[0] - yaw2_s))
    assert np.all(np.diff(hitch_s) <= 1e-12)

    # Turn: tractor yaw rate 0.3 rad/s, varying speed; trailer lags.
    yaw1_t = 0.3 * t
    v_t = 2.0 + 0.05 * t
    yaw2_t = ev.trailer_yaw_rk4_torch(
        torch.tensor(yaw1_t[None, :], dtype=torch.float64),
        torch.tensor(v_t[None, :], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([v_t[0]], dtype=torch.float64),
        dt, l2, hitch_offset,
    ).numpy()[0]
    ref_t = _scalar_rk4_reference(yaw1_t, v_t, 0.0, v_t[0], dt, l2, hitch_offset)
    np.testing.assert_allclose(yaw2_t, ref_t, atol=1e-10)
    # Trailer heading lags tractor heading in a left turn (hitch = yaw1-yaw2 > 0).
    hitch_t = ex.wrap_angle(yaw1_t - yaw2_t)
    assert np.all(hitch_t > 0.0)
    assert np.all(np.diff(hitch_t) >= -1e-12)


# ---------------------------------------------------------------------------
# Metric evaluator
# ---------------------------------------------------------------------------


def _make_straight_traj(n_frames=1, v=2.0, x0=0.0, y=0.0, yaw=0.0, kappa=0.0):
    h = 40
    t = np.arange(1, h + 1) * 0.1
    traj = np.zeros((n_frames, 1, h, 5), dtype=np.float32)
    traj[:, 0, :, 0] = x0 + v * t
    traj[:, 0, :, 1] = y
    traj[:, 0, :, 2] = yaw
    traj[:, 0, :, 3] = v
    traj[:, 0, :, 4] = kappa
    return traj


def _eval_single(traj, obs, road_bounds, centerlines, hitch0=0.0):
    n = traj.shape[0]
    ego = np.zeros((n, 5), dtype=np.float32)
    ego[:, 3] = 2.0
    obs_arr = np.asarray(obs, dtype=np.float32).reshape(n, -1, 7)
    seg_a, seg_b, seg_mask = ev.build_segments_batch(
        np.asarray(centerlines, dtype=np.float32),
    )
    return ev.evaluate_trajectories_batch(
        trajs=traj,
        ego=ego,
        hitch0=np.full((n,), hitch0, dtype=np.float32),
        obs=obs_arr,
        road_bounds=np.asarray(road_bounds, dtype=np.float32).reshape(n, 2),
        seg_a=seg_a,
        seg_b=seg_b,
        seg_mask=seg_mask,
        params=ev.EvalParams(),
        lane_half_width=3.25,
        device="cpu",
    )


def test_metric_obstacle_collision_and_gaps():
    far_obs = np.array([30.0, 10.0, 0.0, 0.0, 0.0, 2.0, 2.0], dtype=np.float32)
    near_obs = np.array([8.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0], dtype=np.float32)
    road = np.array([-5.625, 5.625], dtype=np.float32)
    cl_none = np.full((1, 3, 24, 2), np.nan, dtype=np.float32)

    traj = _make_straight_traj()
    out_far = _eval_single(traj, far_obs, road, cl_none)
    assert out_far["coll"][0, 0] == 0.0
    assert out_far["trl_gap"][0, 0] > 5.0

    # Static obstacle directly ahead is hit by both tractor and trailer.
    out_near = _eval_single(traj, near_obs, road, cl_none)
    assert out_near["coll"][0, 0] == 1.0
    assert out_near["trl_coll"][0, 0] == 1.0
    assert out_near["trc_coll"][0, 0] == 1.0
    assert out_near["trl_gap"][0, 0] < 0.0


def test_metric_dac_corridor_and_road_fallback():
    traj = _make_straight_traj()
    obs = np.array([30.0, 10.0, 0.0, 0.0, 0.0, 2.0, 2.0], dtype=np.float32)

    # Fallback to road_bounds when no centerline: wide road passes, narrow fails.
    cl_none = np.full((1, 3, 24, 2), np.nan, dtype=np.float32)
    out_wide = _eval_single(traj, obs, np.array([-5.625, 5.625]), cl_none)
    assert out_wide["dac_ok"][0, 0] == 1.0
    out_narrow = _eval_single(traj, obs, np.array([0.2, 1.0]), cl_none)
    assert out_narrow["dac_ok"][0, 0] == 0.0

    # Curved corridor from centerline along x axis at y=0.
    xs = np.linspace(-10.0, 20.0, 24)
    lane = np.stack([xs, np.zeros_like(xs)], axis=-1)
    cl = np.full((1, 3, 24, 2), np.nan, dtype=np.float32)
    cl[0, 0] = lane
    out_corr_ok = _eval_single(traj, obs, np.array([-5.625, 5.625]), cl)
    assert out_corr_ok["dac_ok"][0, 0] == 1.0
    # lane_half_width=1.0 < disc radius 1.528 must fail even with centerline.
    seg_a, seg_b, seg_mask = ev.build_segments_batch(cl)
    out_corr_narrow = ev.evaluate_trajectories_batch(
        trajs=traj,
        ego=np.array([[0, 0, 0, 2.0, 0]], dtype=np.float32),
        hitch0=np.zeros((1,), dtype=np.float32),
        obs=obs.reshape(1, 1, 7),
        road_bounds=np.array([[-5.625, 5.625]], dtype=np.float32),
        seg_a=seg_a,
        seg_b=seg_b,
        seg_mask=seg_mask,
        params=ev.EvalParams(),
        lane_half_width=1.0,
        device="cpu",
    )
    assert out_corr_narrow["dac_ok"][0, 0] == 0.0


def test_metric_comfort_progress_and_trailer_yaw():
    h = 40
    t = np.arange(1, h + 1) * 0.1
    traj = np.zeros((1, 1, h, 5), dtype=np.float32)
    traj[0, 0, :, 0] = 2.0 * t
    traj[0, 0, :, 1] = 0.0
    traj[0, 0, :, 2] = 0.0
    traj[0, 0, :, 3] = 3.0
    traj[0, 0, :, 4] = 0.01 * np.arange(h)
    obs = np.array([30.0, 10.0, 0.0, 0.0, 0.0, 2.0, 2.0], dtype=np.float32)
    cl_none = np.full((1, 3, 24, 2), np.nan, dtype=np.float32)

    out = _eval_single(traj, obs, np.array([-5.625, 5.625]), cl_none)
    assert out["progress_4s"][0, 0] == pytest.approx(8.0, abs=1e-4)
    assert out["max_alat"][0, 0] == pytest.approx(9.0 * 0.39, abs=1e-4)
    assert out["max_dkappa"][0, 0] == pytest.approx(0.01, abs=1e-5)
    assert out["max_hitch_deg"][0, 0] == pytest.approx(0.0, abs=1e-4)

    # Initial hitch must appear in the max hitch angle.
    out_hitch = _eval_single(traj, obs, np.array([-5.625, 5.625]), cl_none, hitch0=0.2)
    # Straight motion slightly relaxes the initial hitch; first-step value dominates.
    assert 0.9 * math.degrees(0.2) < out_hitch["max_hitch_deg"][0, 0] <= math.degrees(0.2) + 1e-3
    # RK4 trailer yaw must be returned and be finite.
    assert np.all(np.isfinite(out_hitch["trailer_yaw"]))

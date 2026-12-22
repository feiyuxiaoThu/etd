"""End-to-end closed-loop 49t articulated truck evaluation on real HR cohort TFRecords.

Reads real HR truck issue cases (e.g.
``planning_rollout_runner/cohorts/hr_truck_20261204_v1/tfrecords/bucket_m.tfrecord``)
using ``planning_rollout_runner``'s pure-Python ``tfrecord_wire`` parser, drives
the real ``ArticulatedTrailerActuator`` (49t RK4 trailer kinematics) in closed
loop, and compares:

* ``Upstream-Raw``   — tractor-only upstream planner SUT (logged/noisy prior).
* ``Upstream+OTMPC`` — :class:`OTMPCTrailerPostProcessSUT` wrapping the upstream
  SUT with 49t 8-disc exact OBB + RK4 trailer SCD refinement & MRM gate.

Usage::

    PYTHONPATH=/home/xfyai/workspace/projects/planning_rollout_runner \
      .venv/bin/python scripts/eval_hr_truck_cohort.py
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np

PRR_ROOT = Path("/home/xfyai/workspace/projects/planning_rollout_runner")
if str(PRR_ROOT) not in sys.path:
    sys.path.insert(0, str(PRR_ROOT))

from planning_rollout_runner.actuators.articulated import (  # noqa: E402
    ArticulatedTrailerActuator,
)
from planning_rollout_runner.actuators.base import EgoDynamicState  # noqa: E402
from planning_rollout_runner.scenarios.tfrecord_wire import (  # noqa: E402
    Example,
    iter_tfrecord,
)
from planning_rollout_runner.sut.base import (  # noqa: E402
    ObservationFrame,
    PlannedTrajectory,
)

from etd.planning.adapters import OTMPCTrailerPostProcessSUT  # noqa: E402
from etd.planning.scd import SCDConfig  # noqa: E402
from etd.planning.truck import TruckModel, TruckPlannerConfig, TruckScenario  # noqa: E402


@dataclass(frozen=True)
class HRTruckCase:
    case_id: str
    dt_s: float
    # Ego ground-truth trajectory (T, 4): [x, y, yaw, speed]
    ego_gt: np.ndarray
    # Other agents: (T, K, 3) [x, y, yaw], (T, K, 2) [vx, vy], (T, K, 2) [L, W], (T, K) valid
    agents_pose: np.ndarray
    agents_vel: np.ndarray
    agents_size: np.ndarray
    agents_valid: np.ndarray


def _get_cur_fut(fm, n_obj: int, prefix: str, kind: str = "float") -> np.ndarray:
    if kind == "float":
        cur = np.asarray(fm[f"state/current/{prefix}"].float_list.value, dtype=np.float32)
        fut = np.asarray(fm[f"state/future/{prefix}"].float_list.value, dtype=np.float32)
    else:
        cur = np.asarray(fm[f"state/current/{prefix}"].int64_list.value, dtype=np.int64)
        fut = np.asarray(fm[f"state/future/{prefix}"].int64_list.value, dtype=np.int64)
    return np.concatenate([cur.reshape(n_obj, 1), fut.reshape(n_obj, -1)], axis=1)


def load_hr_truck_cases(tfrecord_path: str | Path, dt_s: float = 0.1) -> list[HRTruckCase]:
    """Parse ScenarioMax/Waymax TFRecord truck cases without TensorFlow/Waymax."""
    cases: list[HRTruckCase] = []
    for idx, raw in enumerate(iter_tfrecord(tfrecord_path)):
        ex = Example.FromString(raw)
        fm = ex.features.feature
        sid = (
            fm["scenario/id"].bytes_list.value[0].decode("utf-8")
            if "scenario/id" in fm and fm["scenario/id"].bytes_list.value
            else f"case_{idx}"
        )

        is_sdc = np.asarray(fm["state/is_sdc"].int64_list.value, dtype=np.int64)
        n_obj = len(is_sdc)
        sdc_i = int(np.argmax(is_sdc))

        xs = _get_cur_fut(fm, n_obj, "x")
        ys = _get_cur_fut(fm, n_obj, "y")
        yaws = _get_cur_fut(fm, n_obj, "bbox_yaw")
        vxs = _get_cur_fut(fm, n_obj, "velocity_x")
        vys = _get_cur_fut(fm, n_obj, "velocity_y")
        lens = _get_cur_fut(fm, n_obj, "length")
        wids = _get_cur_fut(fm, n_obj, "width")
        valids = _get_cur_fut(fm, n_obj, "valid", kind="int") > 0

        speeds = np.hypot(vxs, vys)
        ego_gt = np.stack([xs[sdc_i], ys[sdc_i], yaws[sdc_i], speeds[sdc_i]], axis=-1)

        other_mask = np.arange(n_obj) != sdc_i
        # Transpose to (T, N_other, ...)
        ap = np.stack(
            [xs[other_mask], ys[other_mask], yaws[other_mask]], axis=-1,
        ).transpose(1, 0, 2)
        av = np.stack([vxs[other_mask], vys[other_mask]], axis=-1).transpose(1, 0, 2)
        asz = np.stack([lens[other_mask], wids[other_mask]], axis=-1).transpose(1, 0, 2)
        aval = valids[other_mask].transpose(1, 0)

        cases.append(
            HRTruckCase(
                case_id=sid,
                dt_s=dt_s,
                ego_gt=ego_gt.astype(np.float32),
                agents_pose=ap.astype(np.float32),
                agents_vel=av.astype(np.float32),
                agents_size=asz.astype(np.float32),
                agents_valid=aval,
            )
        )
    return cases


class _TractorOnlyUpstreamSUT:
    """Simulated two-stage tractor-only E2E SUT (8 x 0.5 s ENU waypoints)."""

    model_tag = "hr_tractor_upstream"
    model_sha256 = "sim"
    includes_trailer_path_optimizer = False

    def __init__(self, case: HRTruckCase, lateral_bias_m: float = 0.0) -> None:
        self.case = case
        self.lateral_bias_m = float(lateral_bias_m)

    def reset(self, scenario_metadata=None) -> None:
        _ = scenario_metadata

    def step(self, obs: ObservationFrame) -> PlannedTrajectory:
        t_idx = obs.step_index
        rel_times = np.array([0.5 * (k + 1) for k in range(8)], dtype=np.float32)
        gt = self.case.ego_gt
        t_max = gt.shape[0] - 1

        pts = np.zeros((8, 4), dtype=np.float32)
        for k in range(8):
            j = min(t_idx + 5 * (k + 1), t_max)
            pts[k] = gt[j]
            if self.lateral_bias_m != 0.0:
                ny = math.cos(float(gt[j, 2]))
                nx = -math.sin(float(gt[j, 2]))
                ramp = (k + 1) / 8.0
                pts[k, 0] += self.lateral_bias_m * ramp * nx
                pts[k, 1] += self.lateral_bias_m * ramp * ny
        return PlannedTrajectory(
            points_enu=pts,
            rel_times_s=rel_times,
            valid_mask=np.ones((8,), dtype=bool),
        )


def run_case_closed_loop(
    case: HRTruckCase,
    sut,
    max_steps: int = 80,
) -> dict[str, float]:
    """Drive ``sut`` with the real 49t ``ArticulatedTrailerActuator`` in closed loop."""
    actuator = ArticulatedTrailerActuator({"profile_id": "articulated_truck_49t_v1"})
    model = TruckModel()

    e0 = case.ego_gt[0]
    ego = EgoDynamicState(
        x=float(e0[0]),
        y=float(e0[1]),
        yaw_rad=float(e0[2]),
        speed_mps=float(e0[3]),
        steer_rad=0.0,
        accel_mps2=0.0,
        a_lat_mps2=0.0,
        trailer_yaw_rad=float(e0[2]),
        hitch_angle_rad=0.0,
    )
    sut.reset({"case_id": case.case_id})

    n_steps = min(max_steps, case.ego_gt.shape[0] - 1)
    min_trc_gap = math.inf
    min_trl_gap = math.inf
    max_hitch_deg = 0.0
    max_alat = 0.0
    mrm_frames = 0
    collided = False
    times_ms: list[float] = []
    start_xy = (ego.x, ego.y)

    for step_idx in range(n_steps):
        obs = ObservationFrame(
            step_index=step_idx,
            timestamp_s=step_idx * case.dt_s,
            ego_state=ego,
            agents_pose=case.agents_pose[step_idx],
            agents_vel=case.agents_vel[step_idx],
            agents_size=case.agents_size[step_idx],
            agents_valid_mask=case.agents_valid[step_idx],
        )
        t0 = time.perf_counter()
        traj = sut.step(obs)
        times_ms.append((time.perf_counter() - t0) * 1e3)
        if bool((traj.diagnostics or {}).get("otmpc_mrm_triggered", False)):
            mrm_frames += 1

        res = actuator.step(
            ego,
            traj.points_enu,
            case.dt_s,
            rel_times_s=traj.rel_times_s,
            valid_mask=traj.valid_mask,
        )
        ego = res.next_state

        # Evaluate exact 8-disc (tractor + 13m trailer) OBB clearance against real HR agents
        valid_idx = np.flatnonzero(case.agents_valid[step_idx])
        if len(valid_idx) > 0:
            ap = case.agents_pose[step_idx, valid_idx]
            av = case.agents_vel[step_idx, valid_idx]
            asz = np.maximum(case.agents_size[step_idx, valid_idx], 0.3)
            st7 = jnp.array(
                [
                    ego.x, ego.y, ego.yaw_rad, ego.speed_mps,
                    ego.accel_mps2, ego.steer_rad,
                    ego.trailer_yaw_rad if ego.trailer_yaw_rad is not None else ego.yaw_rad,
                ],
                dtype=jnp.float32,
            )
            sc = TruckScenario(
                initial_state=st7,
                obstacles=jnp.asarray(ap[:, :2]),
                obstacle_radii=jnp.zeros((len(valid_idx),), dtype=jnp.float32),
                obstacle_velocities=jnp.asarray(av),
                obstacle_yaws=jnp.asarray(ap[:, 2]),
                obstacle_sizes=jnp.asarray(asz),
                model=model,
            )
            t_g, tr_g = sc.swept_tractor_trailer_gaps(
                st7, jnp.zeros((2,), dtype=jnp.float32), n_substeps=1,
            )
            min_trc_gap = min(min_trc_gap, float(t_g))
            min_trl_gap = min(min_trl_gap, float(tr_g))
            if min(float(t_g), float(tr_g)) < 0.0:
                collided = True

        max_hitch_deg = max(max_hitch_deg, abs(math.degrees(float(ego.hitch_angle_rad))))
        max_alat = max(max_alat, abs(float(ego.a_lat_mps2)))

    progress = math.hypot(ego.x - start_xy[0], ego.y - start_xy[1])
    return {
        "collided": float(collided),
        "trc_gap": min_trc_gap if math.isfinite(min_trc_gap) else 99.0,
        "trl_gap": min_trl_gap if math.isfinite(min_trl_gap) else 99.0,
        "hitch_deg": max_hitch_deg,
        "alat": max_alat,
        "progress_m": progress,
        "mrm": float(mrm_frames),
        "ms": float(np.median(times_ms[1:])) if len(times_ms) > 1 else float(times_ms[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tfrecord",
        default=(
            "/home/xfyai/workspace/projects/planning_rollout_runner/"
            "cohorts/hr_truck_20261204_v1/tfrecords/bucket_m.tfrecord"
        ),
    )
    parser.add_argument("--max-steps", type=int, default=60)
    args = parser.parse_args()

    cases = load_hr_truck_cases(args.tfrecord)
    print(f"Loaded {len(cases)} real HR 49t truck issue cases from {args.tfrecord}")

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

    header = (
        f"{'case_id':<22} {'sut':<15} {'coll':>4} {'trc_g':>6} {'trl_g':>6} "
        f"{'hitch°':>7} {'alat':>6} {'prog_m':>7} {'mrm':>4} {'ms/tk':>7}"
    )
    print()
    print(header)
    print("-" * len(header))

    for case in cases:
        raw_sut = _TractorOnlyUpstreamSUT(case)
        ot_sut = OTMPCTrailerPostProcessSUT(
            _TractorOnlyUpstreamSUT(case), config=cfg, lane_half_width=8.0, seed=0,
        )
        for label, sut in (("Upstream-Raw", raw_sut), ("Upstream+OTMPC", ot_sut)):
            m = run_case_closed_loop(case, sut, max_steps=args.max_steps)
            print(
                f"{case.case_id:<22} {label:<15} {int(m['collided']):>4d} "
                f"{m['trc_gap']:>6.2f} {m['trl_gap']:>6.2f} {m['hitch_deg']:>7.1f} "
                f"{m['alat']:>6.2f} {m['progress_m']:>7.1f} {int(m['mrm']):>4d} "
                f"{m['ms']:>7.1f}"
            )
    print()


if __name__ == "__main__":
    main()

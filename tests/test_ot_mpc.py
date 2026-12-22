"""Tests for the 2D planning prototype: dynamics, target, OT-MPC, MPPI.

The closed-loop tests are deliberately small (32 particles, 8 proposals,
2 ETD iterations, 20-step horizon) so the suite stays fast; they still
exercise the full pipeline — rollout, Sinkhorn coupling, categorical
resampling, warm-start shift, and execution.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from etd.planning.ot_mpc import (
    MPPIPlanner,
    OTMPCPlanner,
    PlannerConfig,
    PlannerState,
    _shift,
    run_closed_loop,
)
from etd.planning.scenarios import (
    SCENARIOS,
    dense_clutter_scenario,
    dynamic_crossing_scenario,
    narrow_corridor_scenario,
)
from etd.planning.vehicle import (
    Scenario,
    VehicleModel,
    VehiclePlanningTarget,
    obstacle_gaps,
)
from etd.types import Target

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_scenario(**kw) -> Scenario:
    """Symmetric single-obstacle scenario; kwargs override fields."""
    base = dict(
        initial_state=jnp.array([0.0, 0.0, 0.0, 0.0]),
        goal=jnp.array([10.0, 0.0]),
        obstacles=jnp.array([[5.0, 0.0]]),
        obstacle_radii=jnp.array([1.0]),
    )
    base.update(kw)
    return Scenario(**base)


FAST_CONFIG = PlannerConfig(
    horizon=20, n_particles=32, n_proposals=8, n_iterations=2,
)


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------


def test_rollout_shapes():
    """A batch rollout returns one state per control."""
    target = make_scenario().target(jnp.zeros(4), horizon=20)

    states = target.rollout_sequences(jnp.zeros((5, 40)))
    assert states.shape == (5, 20, 4)
    assert jnp.all(jnp.isfinite(states))


def test_straight_line_rollout_matches_closed_form():
    """Full-throttle, zero-steer rollout equals the closed-form arc length."""
    model = VehicleModel(dt=0.1, a_max=2.0, v_max=2.0, v_min=0.0)
    state = jnp.array([0.0, 0.0, 0.0, 0.0])
    controls = jnp.tile(jnp.array([1.0, 0.0]), (10, 1))

    traj = model.rollout(state, controls)

    # v_k = min(2.0, 0.2 * k); semi-implicit Euler => x_T = dt * sum v_k.
    v = jnp.minimum(0.2 * jnp.arange(1, 11), 2.0)
    expected_x = 0.1 * jnp.sum(v)

    assert traj.shape == (10, 4)
    assert jnp.allclose(traj[-1, 0], expected_x, atol=1e-5)
    assert jnp.allclose(traj[:, 1], 0.0, atol=1e-6)
    assert jnp.allclose(traj[:, 2], 0.0, atol=1e-6)


def test_steering_turns_left_for_positive_control():
    """Positive normalized steering increases yaw and moves the car in +y."""
    model = VehicleModel()
    state = jnp.array([0.0, 0.0, 0.0, 1.0])
    controls = jnp.tile(jnp.array([1.0, 1.0]), (10, 1))

    traj = model.rollout(state, controls)

    assert traj[-1, 2] > 0.0
    assert traj[-1, 1] > 0.0


def test_control_bounds_clip_speed():
    """Velocity saturates at ``v_max`` and never goes below ``v_min``."""
    model = VehicleModel(v_min=0.0, v_max=1.5, a_max=5.0, dt=0.1)
    state = jnp.array([0.0, 0.0, 0.0, 0.0])

    up = model.rollout(state, jnp.tile(jnp.array([1.0, 0.0]), (40, 1)))
    down = model.rollout(
        jnp.array([0.0, 0.0, 0.0, 1.0]),
        jnp.tile(jnp.array([-1.0, 0.0]), (40, 1)),
    )

    assert jnp.all(up[:, 3] <= 1.5 + 1e-6)
    assert jnp.all(down[:, 3] >= 0.0 - 1e-6)
    assert jnp.isclose(up[-1, 3], 1.5)
    assert jnp.isclose(down[-1, 3], 0.0)


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------


def test_target_satisfies_protocol():
    """The planning target implements dim / log_prob / score."""
    target = make_scenario().target(jnp.zeros(4), horizon=20)

    assert isinstance(target, Target)
    assert target.dim == 40


def test_target_log_prob_is_negative_cost_over_temperature():
    """log_prob and cost are consistent, and score is zero."""
    target = make_scenario(temperature=5.0).target(jnp.zeros(4), horizon=20)
    key = jax.random.key(0)
    controls = jax.random.uniform(key, (7, 40), minval=-1.0, maxval=1.0)

    cost = target.cost(controls)
    log_prob = target.log_prob(controls)

    assert cost.shape == (7,)
    assert jnp.allclose(log_prob, -cost / 5.0)
    assert jnp.allclose(target.score(controls), 0.0)


def test_obstacle_term_penalizes_a_collision_path():
    """The obstacle term is exactly the extra cost of driving through one."""
    # Start just before the obstacle so full throttle drives straight into it.
    start = jnp.array([3.0, 0.0, 0.0, 1.0])
    colliding = make_scenario(obstacle_weight=200.0).target(start, horizon=20)
    free = make_scenario(obstacle_weight=0.0).target(start, horizon=20)
    straight = jnp.tile(jnp.array([1.0, 0.0]), (1, 20))

    path = colliding.rollout_sequences(straight)[0]
    assert jnp.min(jnp.linalg.norm(path[:, :2] - jnp.array([5.0, 0.0]), axis=-1)) < 1.3

    penalty = colliding.cost(straight)[0] - free.cost(straight)[0]
    assert penalty > 0.0


def test_bimodal_mean_collides_where_each_mode_clears():
    """The mechanism behind the OT-MPC / MPPI split, tested without sampling.

    Two control sequences that both clear the obstacle on opposite sides
    have near-equal cost; their arithmetic mean drives through it.  A
    barycentric (weighted-mean) update is therefore guaranteed to fail on
    a symmetric obstacle, while a categorical update commits to one mode.
    """
    target = make_scenario().target(jnp.array([2.0, 0.0, 0.0, 1.0]), horizon=25)
    obstacle = jnp.array([5.0, 0.0])

    key = jax.random.key(7)
    candidates = jax.random.uniform(key, (8000, 50), minval=-1.0, maxval=1.0)
    costs = target.cost(candidates)
    positions = target.rollout_sequences(candidates)[..., :2]
    gaps = jnp.min(
        jnp.linalg.norm(positions - obstacle, axis=-1), axis=1,
    ) - (1.0 + 0.3)
    y_max = positions[..., 1].max(axis=1)
    y_min = positions[..., 1].min(axis=1)

    def best(mask):
        masked = jnp.where(mask & (gaps > 0.05), costs, jnp.inf)
        i = jnp.argmin(masked)
        return i, masked[i], gaps[i]

    left, cost_left, gap_left = best(y_max > 0.9)
    right, cost_right, gap_right = best(y_min < -0.9)
    mean = 0.5 * (candidates[left] + candidates[right])
    mean_gap = float(jnp.min(jnp.linalg.norm(
        target.rollout_sequences(mean[None])[0, :, :2] - obstacle, axis=-1,
    )) - 1.3)

    # Both modes clear, at comparable cost.
    assert float(gap_left) > 0.0
    assert float(gap_right) > 0.0
    assert abs(float(cost_left) - float(cost_right)) < 0.2 * float(cost_left)
    # Their mean does not.
    assert mean_gap < 0.0


def test_box_violation_is_penalized():
    """Controls outside [-1, 1] cost strictly more than the clipped version."""
    target = make_scenario().target(jnp.zeros(4), horizon=20)
    in_box = jnp.full((1, 40), 0.5)
    out_of_box = jnp.full((1, 40), 3.0)

    assert target.cost(out_of_box)[0] > target.cost(in_box)[0]


def test_target_is_a_pytree():
    """The target survives jit round-trips and equality of leaves."""
    target = make_scenario().target(jnp.zeros(4), horizon=20)

    leaves, treedef = jax.tree_util.tree_flatten(target)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)

    assert isinstance(restored, VehiclePlanningTarget)
    assert restored.horizon == target.horizon
    assert restored.model == target.model
    assert jnp.array_equal(restored.goal, target.goal)


def test_swept_min_gap_never_overestimates_clearance():
    """The swept clearance is the minimum over the segment, not the start.

    The closed-loop driver used to test clearance only at the frame
    start, which reports a clear gap for the frame that actually drives
    into the obstacle.  ``swept_min_gap`` covers the segment, so it is
    bounded by both endpoint gaps.
    """
    scenario = make_scenario()
    # One 0.2 m step: start 1.4 m from the obstacle centre (clear), end
    # 1.2 m (inside the 1.3 m contact distance).
    state = jnp.array([3.6, 0.0, 0.0, 2.0])
    straight = jnp.array([1.0, 0.0])

    start_gap = float(scenario.min_gap(state[:2]))
    end_gap = float(scenario.min_gap(scenario.model.step_state(state, straight)[:2]))
    swept_gap = float(scenario.swept_min_gap(state, straight))

    assert start_gap > 0.0
    assert end_gap < 0.0
    assert swept_gap <= min(start_gap, end_gap) + 1e-6
    assert swept_gap < 0.0


def test_obstacle_gaps_sign():
    """Gaps are positive outside the contact distance and negative inside."""
    obstacles = jnp.array([[0.0, 0.0]])
    radii = jnp.array([1.0])

    far = obstacle_gaps(jnp.array([3.0, 0.0]), obstacles, radii, 0.3)
    inside = obstacle_gaps(jnp.array([1.0, 0.0]), obstacles, radii, 0.3)

    assert jnp.allclose(far, 1.7)
    assert jnp.allclose(inside, -0.3)


# ---------------------------------------------------------------------------
# Planner mechanics
# ---------------------------------------------------------------------------


def test_shift_drops_first_control_and_repeats_last():
    """Warm-start shift is a one-step left shift with last-control repeat."""
    controls = jnp.arange(12, dtype=jnp.float32).reshape(2, 6)

    shifted = _shift(controls)

    assert jnp.array_equal(shifted[0], jnp.array([2.0, 3.0, 4.0, 5.0, 4.0, 5.0]))
    assert jnp.array_equal(shifted[1], jnp.array([8.0, 9.0, 10.0, 11.0, 10.0, 11.0]))


def test_otmpc_single_step_returns_bounded_control():
    """One planning call returns a finite control inside the box."""
    scenario = make_scenario()
    planner = OTMPCPlanner(FAST_CONFIG)
    state = planner.reset(jax.random.key(0), scenario)

    u0, new_state, info = planner.plan(
        jax.random.key(1), state, scenario, scenario.initial_state,
    )

    assert u0.shape == (2,)
    assert jnp.all(jnp.isfinite(u0))
    assert jnp.all(jnp.abs(u0) <= 1.0)
    assert new_state.controls.shape == (FAST_CONFIG.n_particles, 40)
    assert new_state.step == 1
    assert jnp.isfinite(info["best_cost"])


def test_otmpc_population_does_not_collapse():
    """Damping < 1 keeps spread in the population instead of one sequence.

    Full replacement (``damping=1.0``) lets the categorical resample
    collapse every particle onto the same proposal; the resulting planner
    is a damped random walk with no ensemble left.
    """
    scenario = make_scenario()
    planner = OTMPCPlanner(FAST_CONFIG)
    state = planner.reset(jax.random.key(0), scenario)

    for i in range(3):
        _, state, _ = planner.plan(
            jax.random.key(i + 1), state, scenario, scenario.initial_state,
        )

    assert float(jnp.std(state.controls)) > 0.2


def test_otmpc_planner_is_jittable():
    """The planning call runs under an outer jit with changing vehicle state."""
    scenario = make_scenario()
    planner = OTMPCPlanner(FAST_CONFIG)
    state = planner.reset(jax.random.key(0), scenario)

    @jax.jit
    def plan(key, st, x):
        return planner.plan(key, st, scenario, x)

    u0, _, _ = plan(jax.random.key(1), state, scenario.initial_state)
    compiled = plan._cache_size()
    # A different vehicle state must not retrace (Scenario is a pytree).
    u1, _, _ = plan(jax.random.key(2), state, jnp.array([1.0, 0.1, 0.2, 0.5]))

    assert u0.shape == u1.shape == (2,)
    assert plan._cache_size() == compiled
    assert not jnp.allclose(u0, u1)


def test_mppi_planner_runs_and_returns_bounded_control():
    """The MPPI baseline exposes the same interface and stays in the box."""
    scenario = make_scenario()
    planner = MPPIPlanner(FAST_CONFIG)
    state = planner.reset(jax.random.key(0), scenario)

    u0, new_state, info = planner.plan(
        jax.random.key(1), state, scenario, scenario.initial_state,
    )

    assert isinstance(new_state, PlannerState)
    assert u0.shape == (2,)
    assert jnp.all(jnp.isfinite(u0))
    assert jnp.all(jnp.abs(u0) <= 1.0)
    assert jnp.isfinite(info["mean_cost"])


# ---------------------------------------------------------------------------
# Closed loop
# ---------------------------------------------------------------------------


def test_otmpc_closed_loop_reaches_goal_without_collision():
    """OT-MPC routes around a centered obstacle and arrives."""
    result = run_closed_loop(
        OTMPCPlanner(FAST_CONFIG), make_scenario(), jax.random.key(0),
        max_frames=120,
    )

    assert not result.collided
    assert result.reached
    assert jnp.min(result.gaps) > 0.0
    assert result.states.shape[1] == 4
    assert result.final_state.shape == (4,)
    assert result.times_ms.shape == result.states.shape[:1]
    assert result.controls.shape == (result.states.shape[0], 2)
    assert jnp.linalg.norm(result.final_state[:2] - make_scenario().goal) <= 0.4


def test_mppi_closed_loop_runs_to_a_verdict():
    """The baseline completes a rollout and reports its outcome."""
    result = run_closed_loop(
        MPPIPlanner(FAST_CONFIG), make_scenario(), jax.random.key(0),
        max_frames=40,
    )

    assert result.states.shape[0] >= 1
    assert result.costs.shape == result.gaps.shape == result.times_ms.shape
    assert isinstance(result.reached, bool)
    assert isinstance(result.collided, bool)


@pytest.mark.parametrize("planner_cls", [OTMPCPlanner, MPPIPlanner])
def test_planners_never_exceed_control_bounds(planner_cls):
    """Executed controls respect the normalized box."""
    result = run_closed_loop(
        planner_cls(FAST_CONFIG), make_scenario(), jax.random.key(0),
        max_frames=25,
    )

    assert jnp.all(jnp.abs(result.controls) <= 1.0 + 1e-6)


# ---------------------------------------------------------------------------
# Dynamic obstacles & complex scenarios
# ---------------------------------------------------------------------------


def test_dynamic_obstacle_prediction_and_advance():
    """Obstacle velocities advance in rollout prediction and closed-loop step."""
    scen = Scenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 0.0]),
        goal=jnp.array([10.0, 0.0]),
        obstacles=jnp.array([[5.0, -1.0]]),
        obstacle_radii=jnp.array([0.5]),
        obstacle_velocities=jnp.array([[0.0, 1.0]]),
    )
    target = scen.target(scen.initial_state, horizon=10)
    obs_traj = target.obstacle_positions_over_horizon()

    assert obs_traj.shape == (10, 1, 2)
    # After 10 steps at dt=0.1 and vy=1.0, y moves from -1.0 to 0.0.
    assert jnp.allclose(obs_traj[-1, 0], jnp.array([5.0, 0.0]), atol=1e-5)

    next_scen = scen.advance_obstacles()
    assert jnp.allclose(next_scen.obstacles[0], jnp.array([5.0, -0.9]), atol=1e-5)


def test_swept_min_gap_accounts_for_moving_obstacle():
    """Swept clearance catches a mid-step crossing with a moving obstacle."""
    # Vehicle moves from (0, 0) to (0.2, 0); obstacle moves from (0.2, 0.9)
    # to (0.0, -0.9) across the midpoint (0.1, 0.0) at s=0.5.
    scen = Scenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 2.0]),
        goal=jnp.array([5.0, 0.0]),
        obstacles=jnp.array([[0.2, 0.9]]),
        obstacle_radii=jnp.array([0.3]),
        obstacle_velocities=jnp.array([[-2.0, -18.0]]),
        vehicle_radius=0.3,
    )
    u = jnp.array([0.0, 0.0])
    start_gap = float(scen.min_gap(scen.initial_state[:2]))
    end_gap = float(
        scen.advance_obstacles().min_gap(
            scen.model.step_state(scen.initial_state, u)[:2]
        )
    )
    swept = float(scen.swept_min_gap(scen.initial_state, u, n_substeps=9))

    assert start_gap > 0.0
    assert end_gap > 0.0
    assert swept < 0.0


def test_closed_loop_advances_dynamic_obstacles():
    """run_closed_loop records moving obstacle centers at each frame."""
    scen = dynamic_crossing_scenario()
    result = run_closed_loop(
        OTMPCPlanner(FAST_CONFIG), scen, jax.random.key(0), max_frames=10,
    )

    assert result.obstacle_positions.shape[0] == result.states.shape[0]
    assert result.obstacle_positions.shape[1:] == scen.obstacles.shape
    if result.states.shape[0] >= 2:
        delta = result.obstacle_positions[1] - result.obstacle_positions[0]
        assert jnp.allclose(delta, scen.model.dt * scen.resolved_velocities, atol=1e-5)


# ---------------------------------------------------------------------------
# ETD variants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant_kw",
    [
        dict(coupling_type="unbalanced", coupling_rho=2.0),
        dict(epsilon=0.25, epsilon_end=0.03),
        dict(mutation_steps=2, mutation_stepsize=0.05),
        dict(update_type="barycentric"),
    ],
)
def test_otmpc_etd_variants_plan_cleanly(variant_kw):
    """Unbalanced, annealed, RWM-mutated, and barycentric variants all run."""
    cfg = PlannerConfig(
        horizon=20, n_particles=24, n_proposals=6, n_iterations=2, **variant_kw,
    )
    scen = make_scenario()
    planner = OTMPCPlanner(cfg)
    state = planner.reset(jax.random.key(0), scen)

    u0, new_state, info = planner.plan(
        jax.random.key(1), state, scen, scen.initial_state,
    )

    assert u0.shape == (2,)
    assert jnp.all(jnp.isfinite(u0))
    assert jnp.all(jnp.isfinite(new_state.controls))
    assert jnp.isfinite(info["coupling_ess"])
    if variant_kw.get("mutation_steps", 0) > 0:
        assert "mutation_acceptance_rate" in info
        assert 0.0 <= float(info["mutation_acceptance_rate"]) <= 1.0


@pytest.mark.parametrize(
    "scen_fn",
    [narrow_corridor_scenario, dense_clutter_scenario, dynamic_crossing_scenario],
)
def test_complex_scenarios_run_without_nan(scen_fn):
    """New benchmark scenarios execute cleanly in closed loop."""
    scen = scen_fn()
    assert scen.obstacles.shape[0] >= 3
    result = run_closed_loop(
        OTMPCPlanner(FAST_CONFIG), scen, jax.random.key(0), max_frames=20,
    )
    assert jnp.all(jnp.isfinite(result.states))
    assert jnp.all(jnp.isfinite(result.costs))
    assert set(SCENARIOS.keys()) >= {"symmetric", "multi", "narrow", "dense", "dynamic"}

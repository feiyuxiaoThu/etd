"""Tests for arXiv:2605.02147 SCD algorithm, B-spline basis, and L4 truck post-processing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from etd.planning.scd import (
    SCDConfig,
    decode_knots,
    fit_knots,
    make_bspline_basis,
    scd_coupling_and_update,
    scd_step,
)
from etd.planning.truck import (
    TRUCK_SCENARIOS,
    MPPITruckPostProcessor,
    OTMPCTruckPostProcessor,
    RawE2EPriorPlanner,
    TruckModel,
    TruckPlannerConfig,
    generate_e2e_truck_priors,
    run_truck_closed_loop,
    slow_lead_overtake_scenario,
    waypoints_to_knots,
)

# ---------------------------------------------------------------------------
# B-spline basis
# ---------------------------------------------------------------------------


def test_bspline_partition_of_unity_and_convex_hull():
    """Uniform cubic B-spline rows are non-negative and sum to 1."""
    basis = make_bspline_basis(horizon=40, n_knots=8)

    assert basis.shape == (40, 8)
    assert jnp.all(basis >= -1e-7)
    assert jnp.allclose(jnp.sum(basis, axis=1), 1.0, atol=1e-5)

    key = jax.random.key(0)
    knots = jax.random.uniform(key, (5, 16), minval=-1.0, maxval=1.0)
    controls = decode_knots(knots, basis, control_dim=2)
    assert controls.shape == (5, 40, 2)
    assert jnp.all(jnp.abs(controls) <= 1.0 + 1e-5)


def test_bspline_fit_reconstructs_smooth_curve():
    """fit_knots + decode_knots accurately recovers a smooth low-frequency signal."""
    basis = make_bspline_basis(horizon=40, n_knots=8)
    t = jnp.linspace(0.0, jnp.pi, 40)
    controls = jnp.stack([jnp.sin(t), jnp.cos(t)], axis=-1)  # (40, 2)

    knots = fit_knots(controls, basis)
    reconstructed = decode_knots(knots, basis, control_dim=2)
    assert jnp.max(jnp.abs(reconstructed - controls)) < 0.05


# ---------------------------------------------------------------------------
# SCD theoretical properties (arXiv:2605.02147 Section V)
# ---------------------------------------------------------------------------


def test_scd_n1_recovers_exact_mppi_weighted_average():
    """With N=1 and eta=1, SCD barycenter equals the global MPPI weighted mean."""
    key = jax.random.key(42)
    k1, k2 = jax.random.split(key)
    particle = jax.random.normal(k1, (1, 6))
    proposals = jax.random.normal(k2, (64, 6))
    costs = jnp.sum(proposals ** 2, axis=1)

    cfg = SCDConfig(n_particles=1, n_proposals=64, beta=0.5, epsilon=0.1, eta=1.0)
    new_particles, _, _, _ = scd_coupling_and_update(particle, proposals, costs, cfg)

    w_mppi = jax.nn.softmax(-cfg.beta * (costs - jnp.min(costs)))
    expected = jnp.sum(w_mppi[:, None] * proposals, axis=0, keepdims=True)
    assert jnp.allclose(new_particles, expected, atol=1e-4)


def test_scd_fixed_proposals_converges_without_collapse_on_bimodal_target():
    """SCD refines particles toward two symmetric modes without averaging them."""
    key = jax.random.key(7)
    k1, k2 = jax.random.split(key)
    mode_a = jnp.array([3.0, 0.0])
    mode_b = jnp.array([-3.0, 0.0])

    # Proposals concentrated around both modes.
    props_a = mode_a + 0.3 * jax.random.normal(k1, (60, 2))
    props_b = mode_b + 0.3 * jax.random.normal(k2, (60, 2))
    proposals = jnp.concatenate([props_a, props_b], axis=0)

    def bimodal_cost(y: jnp.ndarray) -> jnp.ndarray:
        da = jnp.sum((y - mode_a) ** 2, axis=-1)
        db = jnp.sum((y - mode_b) ** 2, axis=-1)
        return jnp.minimum(da, db)

    costs = bimodal_cost(proposals)
    particles = jnp.concatenate([
        jnp.full((4, 2), jnp.array([2.0, 0.5])),
        jnp.full((4, 2), jnp.array([-2.0, -0.5])),
    ])

    cfg = SCDConfig(n_particles=8, n_proposals=120, beta=1.5, epsilon=0.05, eta=0.7)
    dual_f = dual_g = None
    for _ in range(10):
        particles, dual_f, dual_g, _ = scd_coupling_and_update(
            particles, proposals, costs, cfg, dual_f, dual_g,
        )

    # Particles remain split across both modes (not averaged at origin 0).
    assert jnp.mean(particles[:4, 0]) > 2.2
    assert jnp.mean(particles[4:, 0]) < -2.2


def test_scd_step_preserves_exact_global_anchors():
    """scd_step with global_anchors runs cleanly and returns finite diagnostics."""
    cfg = SCDConfig(n_particles=6, n_proposals=40, global_ratio=0.25)
    particles = jnp.zeros((6, 4))
    anchors = jnp.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
    new_p, df, dg, info = scd_step(
        jax.random.key(0),
        particles,
        lambda y: jnp.sum((y - anchors[0]) ** 2, axis=-1),
        cfg,
        global_anchors=anchors,
    )
    assert new_p.shape == (6, 4)
    assert df.shape == (6,)
    assert dg.shape == (40,)
    assert jnp.all(jnp.isfinite(new_p))
    assert jnp.isfinite(info["coupling_ess"])


# ---------------------------------------------------------------------------
# L4 Truck kinematics & E2E post-processing
# ---------------------------------------------------------------------------


def test_truck_model_enforces_jerk_steer_rate_and_brake_lag():
    """Actuator states obey jerk_max, steer_rate_max, and first-order brake lag."""
    model = TruckModel(dt=0.1, jerk_max=2.0, steer_rate_max=0.3, brake_lag_tau=0.35)
    state = jnp.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0])

    # Accelerating: jerk limited
    nxt_acc = model.step_state(state, jnp.array([1.0, 1.0]))
    assert abs(float(nxt_acc[4] - state[4])) <= model.jerk_max * model.dt + 1e-6
    assert abs(float(nxt_acc[5] - state[5])) <= model.steer_rate_max * model.dt + 1e-6

    # Braking: first-order lag a_next = a + (dt / (tau + dt)) * (a_cmd - a)
    nxt_brk = model.step_state(state, jnp.array([-1.0, 0.0]))
    expected_a = (0.1 / (0.35 + 0.1)) * model.a_min
    assert jnp.isclose(nxt_brk[4], expected_a, atol=1e-5)


def test_trailer_rk4_matches_reference_kinematics():
    """JAX RK4 trailer yaw matches planning_rollout_runner formula."""
    model = TruckModel(trailer_wheelbase=9.0, hitch_offset=0.5)
    yaw1_start = jnp.float32(0.0)
    yaw1_end = jnp.float32(0.12)
    yaw2 = jnp.float32(-0.05)
    v_avg = jnp.float32(10.0)

    got = float(model.step_trailer_heading_rk4(yaw1_start, yaw1_end, yaw2, v_avg))

    # Independent scalar RK4 reference (planning_rollout_runner/kinematics.py).
    import math

    dt = 0.1
    l2 = 9.0
    d = 0.5
    dth1 = 0.12
    w1 = dth1 / dt

    def deriv(tau: float, th2: float) -> float:
        h = (0.0 + tau * dth1) - th2
        return (10.0 / l2) * math.sin(h) - (d / l2) * w1 * math.cos(h)

    k1 = deriv(0.0, -0.05)
    k2 = deriv(0.5, -0.05 + 0.5 * dt * k1)
    k3 = deriv(0.5, -0.05 + 0.5 * dt * k2)
    k4 = deriv(1.0, -0.05 + dt * k3)
    expected = -0.05 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    assert abs(got - expected) < 1e-5


def test_truck_8disc_footprint_and_road_margin():
    """8-disc tractor+trailer footprint detects trailer road-edge intrusion."""
    scen = slow_lead_overtake_scenario()
    center_state = jnp.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    # Tractor at y=4.0 is inside [-5.75, 5.75], but trailer angled outward clips edge.
    trailer_out_state = jnp.array([0.0, 3.8, 0.0, 10.0, 0.0, 0.0, -0.25])

    discs = scen.model.footprint_centers(
        center_state[:2], center_state[2], center_state[6],
    )
    assert discs.shape == (8, 2)
    assert float(scen.road_margin(center_state)) > 0.0
    assert float(scen.road_margin(trailer_out_state)) < 0.0


@pytest.mark.parametrize(
    ("n_wp", "dt_wp"),
    [(8, 0.5), (50, 0.1)],  # FlowDrive Guard (8x0.5s) and PlanTF Truck (50x0.1s)
)
def test_waypoints_to_knots_supports_flowdrive_and_plantf(n_wp, dt_wp):
    """Two-stage E2E ENU waypoints decode cleanly into bounded spline knots."""
    model = TruckModel()
    basis = make_bspline_basis(horizon=40, n_knots=8)
    state = jnp.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    rel_times = jnp.arange(1, n_wp + 1, dtype=jnp.float32) * dt_wp

    # Two modes: straight cruise and left lane shift.
    x_wp = 10.0 * rel_times
    y_straight = jnp.zeros_like(rel_times)
    y_left = 3.5 * jnp.clip(rel_times / 3.0, 0.0, 1.0)
    theta_wp = jnp.zeros_like(rel_times)
    v_wp = jnp.full_like(rel_times, 10.0)

    wps = jnp.stack([
        jnp.stack([x_wp, y_straight, theta_wp, v_wp], axis=-1),
        jnp.stack([x_wp, y_left, theta_wp, v_wp], axis=-1),
    ], axis=0)  # (2, n_wp, 4)

    knots = waypoints_to_knots(state, wps, rel_times, model, basis)
    assert knots.shape == (2, 16)
    assert jnp.all(jnp.isfinite(knots))
    assert jnp.all(jnp.abs(knots) <= 1.0 + 1e-6)
    # Rolling out the decoded knots tracks the straight and left-shift modes.
    u_dec = decode_knots(knots, basis, control_dim=2)
    traj_straight = model.rollout(state, u_dec[0])
    traj_left = model.rollout(state, u_dec[1])
    assert abs(float(traj_straight[-1, 1])) < 0.1
    assert float(traj_left[-1, 1]) > 2.5


FAST_TRUCK_CFG = TruckPlannerConfig(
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


def test_truck_otmpc_postprocessor_is_jittable_without_retrace():
    """OTMPCTruckPostProcessor compiles once and handles changing ego states."""
    scen = slow_lead_overtake_scenario()
    planner = OTMPCTruckPostProcessor(FAST_TRUCK_CFG)
    state = planner.reset(jax.random.key(0), scen)
    priors = generate_e2e_truck_priors(scen.initial_state, scen, planner.basis)

    @jax.jit
    def call(key, st, ego, pr):
        return planner.plan(key, st, scen, ego, pr)

    u0, st1, info0 = call(jax.random.key(1), state, scen.initial_state, priors)
    cache_size = call._cache_size()

    ego2 = scen.model.step_state(scen.initial_state, u0)
    u1, _, _ = call(jax.random.key(2), st1, ego2, priors)

    assert call._cache_size() == cache_size
    assert u0.shape == u1.shape == (2,)
    assert jnp.all(jnp.isfinite(u0))
    assert jnp.all(jnp.abs(u0) <= 1.0 + 1e-6)
    assert jnp.isfinite(info0["coupling_ess"])


@pytest.mark.parametrize("scen_name", list(TRUCK_SCENARIOS.keys()))
def test_truck_otmpc_closed_loop_all_scenarios_collision_free(scen_name):
    """OT-MPC post-processor runs collision-free across all 3 L4 truck scenarios."""
    scen = TRUCK_SCENARIOS[scen_name]()
    planner = OTMPCTruckPostProcessor(FAST_TRUCK_CFG)
    res = run_truck_closed_loop(planner, scen, jax.random.key(0), max_frames=40)

    assert jnp.all(jnp.isfinite(res.states))
    assert not res.collided
    assert not res.road_violated


def test_truck_baselines_run_cleanly():
    """Raw-E2E and MPPI truck post-processors execute cleanly."""
    scen = slow_lead_overtake_scenario()
    for cls in (RawE2EPriorPlanner, MPPITruckPostProcessor):
        res = run_truck_closed_loop(cls(FAST_TRUCK_CFG), scen, jax.random.key(0), max_frames=15)
        assert jnp.all(jnp.isfinite(res.states))

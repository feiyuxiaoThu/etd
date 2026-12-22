"""Rolling-horizon optimal-transport MPC and an MPPI baseline.

Both planners act on the same object: a population of *control
sequences* ``u in [-1, 1]^{N x 2H}`` for the kinematic bicycle model in
:mod:`etd.planning.vehicle`.  Each frame runs ``n_iterations`` sampling
rounds, executes the first control, then shifts the horizon and repeats.

They differ in one place — how the population is aggregated:

* :class:`OTMPCPlanner` runs :func:`etd.step.step` with ``score_free``
  proposals and a balanced Sinkhorn coupling.  The update is
  **categorical**: each particle resamples one proposal from its row of
  the coupling, so it commits to a single sample instead of averaging.

* :class:`MPPIPlanner` runs the standard MPPI update: per-particle
  relative-cost softmax weights and a **barycentric (weighted mean)**
  update over the same number of samples.

Both then execute the first control of the lowest-cost particle, and
both share the warm-start shift below, so the aggregation rule is the
only algorithmic difference.

Why the rule matters: on a symmetric obstacle two control sequences that
clear it on opposite sides have near-equal cost, while their arithmetic
mean cuts through it — measured on the cost alone at a mid-course start,
the left and right sequences have gaps of +0.40 m and +0.07 m and costs
1638 and 1707, while their mean has gap -1.15 m and cost 5173.  A
barycentric update pulls every particle toward that mean; a categorical
update does not.

Measured (``scripts/demo_ot_mpc_2d.py --n-seeds 8``, default config):
OT-MPC reached the goal in 8/8 runs on both scenarios; MPPI in 3/8
(symmetric) and 1/8 (multi).  MPPI did not collide — it stalls, holding
short of the obstacle at minimum clearances of 0.04 m and 0.07 m against
OT-MPC's 0.38 m and 0.40 m.  Stalling, not collision, is the observed
barycentric failure mode here.

Note on ``damping``: the categorical update is
``(1 - damping) * x + damping * y`` for the selected proposal ``y``, so
at the default ``damping=0.5`` it is a half step toward a proposal, not
a replacement.  Full replacement (``damping=1.0``) collapses the
population onto a single sequence within a few frames (1 unique of 48
after 3 frames) because the IS weight favours proposals near their own
particle; the planner still reaches, but less reliably (3/6 vs 6/6 over
6 seeds).  The blend is load-bearing, not cosmetic.

Warm start: after each frame every particle's sequence is shifted left
by one control step and the final control is repeated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from etd.planning.vehicle import Scenario
from etd.schedule import Schedule
from etd.step import init as etd_init
from etd.step import step as etd_step
from etd.types import (
    CostConfig,
    CouplingConfig,
    ETDConfig,
    MutationConfig,
    ProposalConfig,
    UpdateConfig,
)

# ---------------------------------------------------------------------------
# Config & state
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlannerConfig:
    """Shared configuration for both planners.

    Attributes:
        horizon: Control-sequence length *H*.
        n_particles: Population size *N*.
        n_proposals: Proposals per particle *M*.
        n_iterations: Sampling rounds per frame *K*.
        sigma: Control perturbation scale in normalized units.
        epsilon: Sinkhorn regularization (OT-MPC only).
        sinkhorn_iterations: Sinkhorn iteration cap (OT-MPC only).
        sinkhorn_tolerance: Sinkhorn convergence tolerance (OT-MPC only).
        damping: Categorical update damping (OT-MPC only).  The update
            is ``(1 - damping) * x + damping * y`` for the selected
            proposal ``y``; 1.0 replaces the particle outright.
        temperature: Target temperature, used by **both** planners.  It
            sets the ETD target's ``log_prob = -cost / temperature`` and
            the MPPI softmax denominator, so one value tunes the shared
            cost landscape rather than handicapping either planner.
        coupling_type: Sinkhorn coupling variant (OT-MPC only):
            ``"balanced"`` or ``"unbalanced"``.
        coupling_rho: Unbalanced Sinkhorn marginal relaxation ratio
            ``tau / epsilon`` (used only when ``coupling_type="unbalanced"``).
        epsilon_end: Final epsilon for per-frame cosine annealing (OT-MPC
            only).  ``None`` keeps ``epsilon`` fixed.
        mutation_steps: Post-transport score-free RWM mutation sub-steps
            per ETD iteration (OT-MPC only).  ``0`` disables mutation.
        mutation_stepsize: Step size for RWM mutation (OT-MPC only).
        update_type: Particle update rule (OT-MPC only):
            ``"categorical"`` or ``"barycentric"``.
    """

    horizon: int = 30
    n_particles: int = 48
    n_proposals: int = 12
    n_iterations: int = 3
    sigma: float = 0.5
    epsilon: float = 0.1
    sinkhorn_iterations: int = 30
    sinkhorn_tolerance: float = 1e-3
    damping: float = 0.5
    temperature: float = 5.0
    coupling_type: str = "balanced"
    coupling_rho: float = 1.0
    epsilon_end: float | None = None
    mutation_steps: int = 0
    mutation_stepsize: float = 0.05
    update_type: str = "categorical"

    @property
    def control_dim(self) -> int:
        """Dimension of one flattened control sequence, ``2 * horizon``."""
        return 2 * self.horizon


class PlannerState(NamedTuple):
    """Planner population.

    Attributes:
        controls: Flattened normalized control sequences, shape ``(N, 2H)``.
        step: Frame counter.
    """

    controls: jnp.ndarray   # (N, 2H)
    step: int               # scalar


def _shift(controls: jnp.ndarray) -> jnp.ndarray:
    """Shift every sequence one step left, repeating the last control.

    Args:
        controls: Control sequences, shape ``(N, 2H)``.

    Returns:
        Shifted sequences, shape ``(N, 2H)``.
    """
    return jnp.concatenate([controls[:, 2:], controls[:, -2:]], axis=1)


def _initial_controls(config: PlannerConfig) -> jnp.ndarray:
    """Neutral initial population: the all-zero control sequence.

    Both planners start from the same neutral sequence, so the comparison
    isolates the aggregation rule rather than the initialization.  The
    zero sequence means "hold still"; the first planning round is what
    introduces motion.

    Args:
        config: Planner configuration.

    Returns:
        Zeros, shape ``(N, 2H)``.
    """
    return jnp.zeros(
        (config.n_particles, config.control_dim), dtype=jnp.float32,
    )


# ---------------------------------------------------------------------------
# OT-MPC
# ---------------------------------------------------------------------------


class OTMPCPlanner:
    """Rolling-horizon MPC whose sampling step is ETD.

    Per frame: ``K`` calls to :func:`etd.step.step` (pooled score-free
    proposals, balanced Sinkhorn, categorical resampling), then the first
    control of the minimum-cost particle is executed.

    Args:
        config: Planner configuration.
    """

    def __init__(self, config: PlannerConfig):
        self.config = config
        schedules: tuple = ()
        if config.epsilon_end is not None:
            schedules = (
                (
                    "epsilon",
                    Schedule(
                        kind="cosine_decay",
                        value=config.epsilon,
                        end=config.epsilon_end,
                    ),
                ),
            )
        mutation = (
            MutationConfig(
                kernel="rwm",
                steps=config.mutation_steps,
                stepsize=config.mutation_stepsize,
                cholesky=False,
            )
            if config.mutation_steps > 0
            else MutationConfig(kernel="none")
        )
        self.etd_config = ETDConfig(
            n_particles=config.n_particles,
            n_iterations=config.n_iterations,
            epsilon=config.epsilon,
            proposal=ProposalConfig(
                type="score_free",
                count=config.n_proposals,
                fdr=False,
                sigma=config.sigma,
            ),
            cost=CostConfig(type="euclidean", normalize="median"),
            coupling=CouplingConfig(
                type=config.coupling_type,
                iterations=config.sinkhorn_iterations,
                tolerance=config.sinkhorn_tolerance,
                rho=config.coupling_rho,
            ),
            update=UpdateConfig(
                type=config.update_type,
                damping=config.damping,
            ),
            mutation=mutation,
            schedules=schedules,
        )
        self._plan = jax.jit(self._plan_impl)

    # -- public API ---------------------------------------------------------

    def reset(self, key: jax.Array, scenario: Scenario) -> PlannerState:
        """Build the initial population.

        Args:
            key: JAX PRNG key (unused; the start is deterministic).
            scenario: Problem definition (unused beyond the horizon).

        Returns:
            Fresh :class:`PlannerState`.
        """
        del key, scenario
        return PlannerState(controls=_initial_controls(self.config), step=0)

    def plan(
        self,
        key: jax.Array,
        state: PlannerState,
        scenario: Scenario,
        start: jnp.ndarray,
    ) -> tuple[jnp.ndarray, PlannerState, dict[str, jnp.ndarray]]:
        """Plan one frame and return the control to execute.

        Args:
            key: JAX PRNG key (consumed).
            state: Current population.
            scenario: Problem definition.
            start: Current vehicle state ``(x, y, yaw, v)``, shape ``(4,)``.

        Returns:
            Tuple ``(u0, new_state, info)`` where ``u0`` is the executed
            normalized control ``(2,)`` and ``info`` holds diagnostics.
        """
        return self._plan(key, state, scenario, start)

    # -- implementation -----------------------------------------------------

    def _plan_impl(
        self,
        key: jax.Array,
        state: PlannerState,
        scenario: Scenario,
        start: jnp.ndarray,
    ) -> tuple[jnp.ndarray, PlannerState, dict[str, jnp.ndarray]]:
        """Jitted body of :meth:`plan`."""
        target = scenario.target(
            start, self.config.horizon, temperature=self.config.temperature,
        )

        # Warm start: continue from the shifted population.
        etd_state = etd_init(
            key, target, self.etd_config, init_positions=_shift(state.controls),
        )

        step_info: dict[str, jnp.ndarray] = {}
        for _ in range(self.config.n_iterations):
            key, sub = jax.random.split(key)
            etd_state, step_info = etd_step(sub, etd_state, target, self.etd_config)

        costs = target.cost(etd_state.positions)      # (N,)
        best = jnp.argmin(costs)

        u0 = etd_state.positions[best, :2]
        new_state = PlannerState(controls=etd_state.positions, step=state.step + 1)

        info = {
            "best_cost": costs[best],
            "mean_cost": jnp.mean(costs),
            "spread": jnp.std(costs),
            "coupling_ess": step_info.get("coupling_ess", jnp.asarray(0.0)),
        }
        if "mutation_acceptance_rate" in step_info:
            info["mutation_acceptance_rate"] = step_info["mutation_acceptance_rate"]
        return u0, new_state, info


# ---------------------------------------------------------------------------
# MPPI baseline
# ---------------------------------------------------------------------------


class MPPIPlanner:
    """Rolling-horizon MPPI baseline with the same interface.

    Identical to :class:`OTMPCPlanner` in every respect except the
    per-particle aggregation: proposals are drawn per particle, weighted
    by a relative-cost softmax, and combined by a **barycentric
    (weighted mean)** update.  The population, sample budget, warm-start
    shift, and argmin selection are shared, so the only difference
    between the two planners is barycentric-mean vs categorical-resample.

    The barycentric mean is the multimodality failure mode: when a
    particle's samples straddle a symmetric obstacle with near-equal
    weight, their mean points into the obstacle, so the updated particle
    is worse than either sample.  The measured symptom is stalling short
    of the obstacle rather than driving into it; see the module docstring
    for the numbers.

    Args:
        config: Planner configuration.
    """

    def __init__(self, config: PlannerConfig):
        self.config = config
        self._plan = jax.jit(self._plan_impl)

    def reset(self, key: jax.Array, scenario: Scenario) -> PlannerState:
        """Build the initial population.

        Args:
            key: JAX PRNG key (unused; the start is deterministic).
            scenario: Problem definition (unused beyond the horizon).

        Returns:
            Fresh :class:`PlannerState`.
        """
        del key, scenario
        return PlannerState(controls=_initial_controls(self.config), step=0)

    def plan(
        self,
        key: jax.Array,
        state: PlannerState,
        scenario: Scenario,
        start: jnp.ndarray,
    ) -> tuple[jnp.ndarray, PlannerState, dict[str, jnp.ndarray]]:
        """Plan one frame and return the control to execute.

        Args:
            key: JAX PRNG key (consumed).
            state: Current population.
            scenario: Problem definition.
            start: Current vehicle state ``(x, y, yaw, v)``, shape ``(4,)``.

        Returns:
            Tuple ``(u0, new_state, info)``.
        """
        return self._plan(key, state, scenario, start)

    def _plan_impl(
        self,
        key: jax.Array,
        state: PlannerState,
        scenario: Scenario,
        start: jnp.ndarray,
    ) -> tuple[jnp.ndarray, PlannerState, dict[str, jnp.ndarray]]:
        """Jitted body of :meth:`plan`."""
        cfg = self.config
        n, m, d = cfg.n_particles, cfg.n_proposals, cfg.control_dim
        target = scenario.target(start, cfg.horizon, temperature=cfg.temperature)

        controls = _shift(state.controls)          # (N, 2H)

        for _ in range(cfg.n_iterations):
            key, sub = jax.random.split(key)
            noise = jax.random.normal(sub, (n, m, d))              # (N, M, 2H)
            proposals = controls[:, None, :] + cfg.sigma * noise   # (N, M, 2H)

            costs = target.cost(proposals.reshape(n * m, d)).reshape(n, m)
            # Standard MPPI: relative costs, softmax weights, barycentric mean.
            log_w = jax.nn.log_softmax(
                -(costs - jnp.min(costs, axis=1, keepdims=True)) / cfg.temperature,
                axis=1,
            )
            w = jnp.exp(log_w)                                     # (N, M)
            controls = jnp.einsum("nm,nmd->nd", w, proposals)      # (N, 2H)

        # Same selection rule as OT-MPC: execute the best particle.
        costs = target.cost(controls)                              # (N,)
        best = jnp.argmin(costs)
        u0 = controls[best, :2]

        new_state = PlannerState(controls=controls, step=state.step + 1)
        info = {
            "best_cost": costs[best],
            "mean_cost": jnp.mean(costs),
            "spread": jnp.std(costs),
        }
        return u0, new_state, info


# ---------------------------------------------------------------------------
# Closed-loop driver
# ---------------------------------------------------------------------------


class RolloutResult(NamedTuple):
    """Outcome of a closed-loop simulation.

    Every per-frame array has the same length ``T``: entry ``t`` describes
    the state the control ``controls[t]`` was applied from.

    Attributes:
        states: Vehicle states the controls were applied from, ``(T, 4)``.
        controls: Executed normalized controls, shape ``(T, 2)``.
        costs: Running cost per executed step, shape ``(T,)``.
        gaps: Minimum obstacle clearance per step, shape ``(T,)``.
        times_ms: Wall-clock time per planning frame, shape ``(T,)``.
        final_state: State after the last executed control, shape ``(4,)``.
        reached: Whether the goal was reached.
        collided: Whether any step penetrated an obstacle.
        obstacle_positions: Obstacle centers at each executed frame,
            shape ``(T, K, 2)``.
    """

    states: jnp.ndarray
    controls: jnp.ndarray
    costs: jnp.ndarray
    gaps: jnp.ndarray
    times_ms: jnp.ndarray
    final_state: jnp.ndarray
    reached: bool
    collided: bool
    obstacle_positions: jnp.ndarray


def run_closed_loop(
    planner,
    scenario: Scenario,
    key: jax.Array,
    max_frames: int = 200,
) -> RolloutResult:
    """Drive *planner* around *scenario* until arrival, collision, or timeout.

    Collision is tested along the swept segment of every step, not only
    at frame boundaries, so a graze between samples is still caught.

    Args:
        planner: :class:`OTMPCPlanner` or :class:`MPPIPlanner`.
        scenario: Problem definition.
        key: JAX PRNG key.
        max_frames: Frame cap.

    Returns:
        A :class:`RolloutResult`.  Trailing arrays are trimmed to the
        number of executed frames.

    Note:
        ``times_ms[0]`` includes XLA compilation on a cold cache.  Callers
        that report timing should warm the planner first; the demo does
        so and reports the median.
    """
    import time

    current_scenario = scenario
    state = planner.reset(key, current_scenario)
    x = current_scenario.initial_state

    states, controls, costs, gaps, times, obs_hist = [], [], [], [], [], []
    reached = False
    collided = False

    for _ in range(max_frames):
        key, sub = jax.random.split(key)
        t0 = time.perf_counter()
        u0, state, _ = planner.plan(sub, state, current_scenario, x)
        u0 = jax.block_until_ready(u0)
        times.append((time.perf_counter() - t0) * 1e3)

        u0 = jnp.clip(u0, -1.0, 1.0)
        gap = current_scenario.swept_min_gap(x, u0)
        states.append(x)
        controls.append(u0)
        costs.append(current_scenario.stage_cost(x, u0))
        gaps.append(gap)
        obs_hist.append(current_scenario.obstacles)

        if gap < 0.0:
            collided = True
            break

        x = current_scenario.model.step_state(x, u0)
        current_scenario = current_scenario.advance_obstacles()
        if jnp.linalg.norm(x[:2] - current_scenario.goal) <= current_scenario.goal_tolerance:
            reached = True
            break

    return RolloutResult(
        states=jnp.stack(states),
        controls=jnp.stack(controls),
        costs=jnp.stack(costs),
        gaps=jnp.stack(gaps),
        times_ms=jnp.asarray(times),
        final_state=x,
        reached=reached,
        collided=collided,
        obstacle_positions=jnp.stack(obs_hist),
    )


__all__ = [
    "MPPIPlanner",
    "OTMPCPlanner",
    "PlannerConfig",
    "PlannerState",
    "RolloutResult",
    "run_closed_loop",
]

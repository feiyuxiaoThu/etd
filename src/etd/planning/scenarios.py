"""Benchmark 2D navigation scenarios for OT-MPC and MPPI evaluation.

Provides static, narrow-corridor, dense-clutter, and dynamic-obstacle
scenarios registered in :data:`SCENARIOS`.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp

from etd.planning.vehicle import Scenario


def symmetric_scenario() -> Scenario:
    """Single obstacle centered on the straight line from start to goal."""
    return Scenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 0.0]),
        goal=jnp.array([10.0, 0.0]),
        obstacles=jnp.array([[5.0, 0.0]]),
        obstacle_radii=jnp.array([1.0]),
    )


def multi_scenario() -> Scenario:
    """Slalom: a lane gate, then a centered obstacle forcing the other lane."""
    return Scenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 0.0]),
        goal=jnp.array([12.0, 0.0]),
        obstacles=jnp.array([[5.0, 2.4], [5.0, -2.4], [9.0, 0.0]]),
        obstacle_radii=jnp.array([0.8, 0.8, 0.9]),
    )


def narrow_corridor_scenario() -> Scenario:
    """Two-wall corridor with a centered choke obstacle creating twin narrow gaps.

    Upper and lower walls leave a +/- 2.6 m channel; a central pillar at
    x=6.0 forces a tight detour (~1.1 m clearance between discs).
    """
    return Scenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 0.0]),
        goal=jnp.array([12.0, 0.0]),
        obstacles=jnp.array([
            [4.0, 2.6], [4.0, -2.6],
            [6.0, 2.6], [6.0, -2.6],
            [8.0, 2.6], [8.0, -2.6],
            [6.0, 0.0],
        ]),
        obstacle_radii=jnp.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.85]),
    )


def dense_clutter_scenario() -> Scenario:
    """Dense obstacle field with multiple homotopy classes and dead-end traps."""
    return Scenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 0.0]),
        goal=jnp.array([14.0, 0.0]),
        obstacles=jnp.array([
            [3.2, 0.1],
            [5.5, 1.8], [5.5, -1.7],
            [7.8, 0.3], [7.8, -2.8],
            [10.0, 1.7], [10.2, -1.2],
            [12.0, 0.2],
        ]),
        obstacle_radii=jnp.array([0.75, 0.75, 0.75, 0.8, 0.75, 0.75, 0.75, 0.7]),
    )


def dynamic_crossing_scenario() -> Scenario:
    """Two moving obstacles crossing the path plus an oncoming blocker.

    Tests constant-velocity rollout prediction and receding-horizon
    replanning as obstacles move across the corridor.
    """
    return Scenario(
        initial_state=jnp.array([0.0, 0.0, 0.0, 0.0]),
        goal=jnp.array([12.0, 0.0]),
        obstacles=jnp.array([
            [4.5, -2.2],
            [7.5, 2.4],
            [10.5, 0.0],
        ]),
        obstacle_radii=jnp.array([0.7, 0.7, 0.75]),
        obstacle_velocities=jnp.array([
            [0.0, 0.65],
            [0.0, -0.55],
            [-0.45, 0.0],
        ]),
    )


SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "symmetric": symmetric_scenario,
    "multi": multi_scenario,
    "narrow": narrow_corridor_scenario,
    "dense": dense_clutter_scenario,
    "dynamic": dynamic_crossing_scenario,
}

__all__ = [
    "SCENARIOS",
    "dense_clutter_scenario",
    "dynamic_crossing_scenario",
    "multi_scenario",
    "narrow_corridor_scenario",
    "symmetric_scenario",
]

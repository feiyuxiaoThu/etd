"""Closed-loop 2D obstacle-avoidance comparison: OT-MPC vs MPPI.

Two scenarios are run for both planners:

* ``symmetric`` — one circular obstacle centered directly on the
  straight-line path to the goal.  Left and right detours are exactly
  equivalent, so the cost landscape is bimodal with equal masses.
* ``multi`` — a slalom: two offset obstacles force a lane choice, then a
  centered obstacle forces the opposite lane.

Usage::

    python scripts/demo_ot_mpc_2d.py                # table + figure
    python scripts/demo_ot_mpc_2d.py --no-plot      # table only
"""

from __future__ import annotations

import argparse
import os
import sys

import jax
import jax.numpy as jnp

from etd.planning.ot_mpc import (
    MPPIPlanner,
    OTMPCPlanner,
    PlannerConfig,
    RolloutResult,
    run_closed_loop,
)
from etd.planning.vehicle import Scenario

# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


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


SCENARIOS = {"symmetric": symmetric_scenario, "multi": multi_scenario}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarize(results: list[RolloutResult]) -> dict:
    """Aggregate a set of seeds into the comparison metrics.

    Args:
        results: Closed-loop outcomes, one per seed.

    Returns:
        Dict of scalar metrics.  ``reached``/``collided`` are success
        counts out of ``len(results)``.
    """
    n = len(results)
    return {
        "n": n,
        "reached": sum(1 for r in results if r.reached),
        "collided": sum(1 for r in results if r.collided),
        "min_gap": min(float(jnp.min(r.gaps)) for r in results),
        "cost": sum(float(jnp.sum(r.costs)) for r in results) / n,
        "ms": float(jnp.median(jnp.concatenate([r.times_ms for r in results]))),
        "frames": sum(len(r.states) for r in results) / n,
    }


def print_table(rows: list[tuple[str, str, dict]]) -> None:
    """Print the comparison table.

    Args:
        rows: ``(scenario, planner, metrics)`` triples.
    """
    header = (
        f"{'scenario':<10} {'planner':<7} {'reached':>8} {'collided':>9} "
        f"{'min gap [m]':>12} {'cost':>9} {'ms/frame':>9} {'frames':>7}"
    )
    print()
    print(header)
    print("-" * len(header))
    for scenario, planner, m in rows:
        print(
            f"{scenario:<10} {planner:<7} "
            f"{m['reached']:>4d}/{m['n']:<3d} {m['collided']:>4d}/{m['n']:<4d} "
            f"{m['min_gap']:>12.2f} {m['cost']:>9.0f} {m['ms']:>9.1f} "
            f"{m['frames']:>7.1f}"
        )
    print()


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def plot_results(
    results: dict[tuple[str, str], RolloutResult],
    rows: list[tuple[str, str, dict]],
    path: str,
) -> None:
    """Save the trajectory comparison figure.

    Trajectories come from one representative seed, but the legend reports
    the aggregate success count so a single lucky or unlucky seed cannot
    be read as the overall result.

    Args:
        results: ``(scenario, planner) -> RolloutResult`` for the seed plotted.
        rows: Aggregate ``(scenario, planner, metrics)`` triples.
        path: Output image path.
    """
    aggregate = {(s, p): m for s, p, m in rows}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ``figures`` is a repo-local package, not an installed one.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from figures.style import setup_style

    setup_style()

    scenario_names = list(dict.fromkeys(name for name, _ in results))
    fig, axes = plt.subplots(
        1, len(scenario_names), figsize=(6.0 * len(scenario_names), 3.2),
        squeeze=False,
    )

    colors = {"OTMPC": "tab:red", "MPPI": "tab:blue"}

    for ax, name in zip(axes[0], scenario_names, strict=True):
        scenario = SCENARIOS[name]()
        obstacles = scenario.obstacles
        for k in range(obstacles.shape[0]):
            ax.add_patch(
                plt.Circle(
                    tuple(obstacles[k]), float(scenario.obstacle_radii[k]),
                    color="0.75", zorder=1,
                )
            )
        ax.plot(*scenario.goal, "k*", markersize=12, zorder=4, label="goal")
        ax.plot(*scenario.initial_state[:2], "ko", markersize=5, zorder=4)

        for planner in ("OTMPC", "MPPI"):
            r = results[(name, planner)]
            # Prepend the start state so the path begins where the car did,
            # then append the final state so it ends where the car stopped.
            states = jnp.concatenate(
                [scenario.initial_state[None], r.states, r.final_state[None]],
                axis=0,
            )
            m = aggregate[(name, planner)]
            ax.plot(
                states[:, 0], states[:, 1], color=colors[planner], linewidth=1.8,
                zorder=3,
                label=f"{planner}: {m['reached']}/{m['n']} reach (this seed)",
            )

        ax.set_title(name)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure written to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true", help="skip the figure")
    parser.add_argument(
        "--out", default="results/ot_mpc_2d.png", help="figure output path",
    )
    parser.add_argument("--seed", type=int, default=0, help="first PRNG seed")
    parser.add_argument(
        "--n-seeds", type=int, default=3,
        help="number of seeds to aggregate (seed, seed+1, ...)",
    )
    parser.add_argument(
        "--max-frames", type=int, default=150, help="frame cap per rollout",
    )
    args = parser.parse_args()

    config = PlannerConfig()
    planners = {"OTMPC": OTMPCPlanner(config), "MPPI": MPPIPlanner(config)}

    results: dict[tuple[str, str], RolloutResult] = {}
    rows: list[tuple[str, str, dict]] = []

    for name in SCENARIOS:
        scenario = SCENARIOS[name]()
        for planner_name, planner in planners.items():
            # Warm the JIT cache once so the first timed frame is not
            # dominated by XLA compilation.
            run_closed_loop(
                planner, scenario, jax.random.key(args.seed), max_frames=1,
            )
            outcomes = [
                run_closed_loop(
                    planner, scenario, jax.random.key(args.seed + offset),
                    max_frames=args.max_frames,
                )
                for offset in range(args.n_seeds)
            ]
            results[(name, planner_name)] = outcomes[0]
            rows.append((name, planner_name, summarize(outcomes)))

    print_table(rows)

    if not args.no_plot:
        plot_results(results, rows, args.out)


if __name__ == "__main__":
    main()

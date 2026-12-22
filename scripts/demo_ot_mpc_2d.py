"""Closed-loop 2D obstacle-avoidance comparison: OT-MPC variants vs MPPI.

Scenarios (defined in :mod:`etd.planning.scenarios`):

* ``symmetric`` — single centered obstacle (bimodal left/right detour).
* ``multi``     — slalom: lane gate followed by a centered obstacle.
* ``narrow``    — walled corridor with a centered choke pillar.
* ``dense``     — dense 8-obstacle clutter with multiple homotopy classes.
* ``dynamic``   — moving crossing and oncoming obstacles.

Planner presets:

* ``OTMPC``        — balanced Sinkhorn + categorical resampling (default).
* ``OTMPC-Unbal``  — unbalanced Sinkhorn coupling (``rho=2.0``).
* ``OTMPC-Anneal`` — per-frame cosine epsilon annealing (``0.25 -> 0.03``).
* ``OTMPC-RWM``    — balanced Sinkhorn + post-transport RWM mutation.
* ``MPPI``         — per-particle softmax barycentric-mean baseline.

Usage::

    python scripts/demo_ot_mpc_2d.py
    python scripts/demo_ot_mpc_2d.py --scenarios symmetric,dynamic --planners OTMPC,OTMPC-Unbal,MPPI
    python scripts/demo_ot_mpc_2d.py --no-plot --n-seeds 5
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Callable

import jax
import jax.numpy as jnp

from etd.planning.ot_mpc import (
    MPPIPlanner,
    OTMPCPlanner,
    PlannerConfig,
    RolloutResult,
    run_closed_loop,
)
from etd.planning.scenarios import SCENARIOS

# ---------------------------------------------------------------------------
# Planner presets
# ---------------------------------------------------------------------------


PLANNER_BUILDERS: dict[str, Callable[[], object]] = {
    "OTMPC": lambda: OTMPCPlanner(PlannerConfig()),
    "OTMPC-Unbal": lambda: OTMPCPlanner(
        PlannerConfig(coupling_type="unbalanced", coupling_rho=2.0),
    ),
    "OTMPC-Anneal": lambda: OTMPCPlanner(
        PlannerConfig(epsilon=0.25, epsilon_end=0.03),
    ),
    "OTMPC-RWM": lambda: OTMPCPlanner(
        PlannerConfig(mutation_steps=2, mutation_stepsize=0.05),
    ),
    "MPPI": lambda: MPPIPlanner(PlannerConfig()),
}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarize(results: list[RolloutResult]) -> dict:
    """Aggregate a set of seeds into comparison metrics."""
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
    """Print the comparison table."""
    header = (
        f"{'scenario':<10} {'planner':<13} {'reached':>8} {'collided':>9} "
        f"{'min gap [m]':>12} {'cost':>9} {'ms/frame':>9} {'frames':>7}"
    )
    print()
    print(header)
    print("-" * len(header))
    for scenario, planner, m in rows:
        print(
            f"{scenario:<10} {planner:<13} "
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
    planner_names: list[str],
    path: str,
) -> None:
    """Save the trajectory comparison figure."""
    aggregate = {(s, p): m for s, p, m in rows}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from figures.style import setup_style

    setup_style()

    scenario_names = list(dict.fromkeys(name for name, _ in results))
    n_scen = len(scenario_names)
    ncols = min(n_scen, 3)
    nrows = math.ceil(n_scen / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.5 * ncols, 3.4 * nrows), squeeze=False,
    )
    flat_axes = [ax for row in axes for ax in row]

    palette = {
        "OTMPC": "tab:red",
        "OTMPC-Unbal": "tab:orange",
        "OTMPC-Anneal": "tab:green",
        "OTMPC-RWM": "tab:purple",
        "MPPI": "tab:blue",
    }

    for ax, name in zip(flat_axes, scenario_names, strict=False):
        scenario = SCENARIOS[name]()
        obstacles = scenario.obstacles
        vel = scenario.resolved_velocities
        for k in range(obstacles.shape[0]):
            center = tuple(float(c) for c in obstacles[k])
            radius = float(scenario.obstacle_radii[k])
            ax.add_patch(
                plt.Circle(center, radius, color="0.75", zorder=1)
            )
            if scenario.has_dynamic_obstacles:
                vx, vy = float(vel[k, 0]), float(vel[k, 1])
                if abs(vx) + abs(vy) > 1e-6:
                    ax.annotate(
                        "",
                        xy=(center[0] + 2.0 * vx, center[1] + 2.0 * vy),
                        xytext=center,
                        arrowprops=dict(arrowstyle="->", color="0.35", lw=1.2),
                        zorder=2,
                    )

        ax.plot(*scenario.goal, "k*", markersize=12, zorder=4, label="goal")
        ax.plot(*scenario.initial_state[:2], "ko", markersize=5, zorder=4)

        for planner in planner_names:
            r = results[(name, planner)]
            states = jnp.concatenate(
                [scenario.initial_state[None], r.states, r.final_state[None]],
                axis=0,
            )
            m = aggregate[(name, planner)]
            ax.plot(
                states[:, 0], states[:, 1],
                color=palette.get(planner, "tab:gray"),
                linewidth=1.6,
                zorder=3,
                label=f"{planner}: {m['reached']}/{m['n']}",
            )

        ax.set_title(name)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="best", fontsize=7)

    for ax in flat_axes[n_scen:]:
        ax.axis("off")

    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"figure written to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_csv(raw: str, valid: dict[str, object], label: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(valid.keys())
    items = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = [s for s in items if s not in valid]
    if unknown:
        raise ValueError(
            f"Unknown {label}: {unknown}. Valid choices: {list(valid.keys())}"
        )
    return items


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
        "--max-frames", type=int, default=160, help="frame cap per rollout",
    )
    parser.add_argument(
        "--scenarios", default="all",
        help=f"comma-separated scenarios or 'all' ({','.join(SCENARIOS)})",
    )
    parser.add_argument(
        "--planners", default="all",
        help=f"comma-separated planners or 'all' ({','.join(PLANNER_BUILDERS)})",
    )
    args = parser.parse_args()

    scenario_names = _parse_csv(args.scenarios, SCENARIOS, "scenarios")
    planner_names = _parse_csv(args.planners, PLANNER_BUILDERS, "planners")
    planners = {name: PLANNER_BUILDERS[name]() for name in planner_names}

    results: dict[tuple[str, str], RolloutResult] = {}
    rows: list[tuple[str, str, dict]] = []

    for name in scenario_names:
        scenario = SCENARIOS[name]()
        for planner_name, planner in planners.items():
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
        plot_results(results, rows, planner_names, args.out)


if __name__ == "__main__":
    main()

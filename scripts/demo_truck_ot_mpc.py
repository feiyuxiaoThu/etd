"""L4 Autonomous Truck E2E Post-Processing Benchmark: Raw-E2E vs MPPI vs OT-MPC (SCD).

Compares three post-processing strategies on multimodal E2E priors across
three highway / arterial L4 heavy-truck scenarios:

* ``overtake`` — slow lead truck + right-lane blocker; left overtake is open.
* ``cut_in``   — adjacent vehicle cuts aggressively into ego lane.
* ``workzone`` — stalled hazard + narrowed workzone corridor + moving truck.

Usage::

    python scripts/demo_truck_ot_mpc.py
    python scripts/demo_truck_ot_mpc.py --n-seeds 5 --no-plot
"""

from __future__ import annotations

import argparse
import os
import sys

import jax
import jax.numpy as jnp

from etd.planning.scd import SCDConfig
from etd.planning.truck import (
    TRUCK_SCENARIOS,
    MPPITruckPostProcessor,
    OTMPCTruckPostProcessor,
    RawE2EPriorPlanner,
    TruckPlannerConfig,
    TruckRolloutResult,
    run_truck_closed_loop,
)


def summarize(results: list[TruckRolloutResult]) -> dict:
    n = len(results)
    return {
        "n": n,
        "reached": sum(1 for r in results if r.reached),
        "collided": sum(1 for r in results if r.collided),
        "trl_coll": sum(1 for r in results if r.trailer_collided),
        "road_viol": sum(1 for r in results if r.road_violated),
        "trc_gap": min(float(jnp.min(r.tractor_gaps)) for r in results),
        "trl_gap": min(float(jnp.min(r.trailer_gaps)) for r in results),
        "max_alat": max(float(jnp.max(r.lat_accels)) for r in results),
        "max_hitch": max(float(jnp.max(r.hitch_angles_deg)) for r in results),
        "mrm": sum(r.mrm_frames for r in results) / n,
        "ms": float(jnp.median(jnp.concatenate([r.times_ms for r in results]))),
        "frames": sum(len(r.states) for r in results) / n,
    }


def print_table(rows: list[tuple[str, str, dict]]) -> None:
    header = (
        f"{'scenario':<10} {'planner':<11} {'reach':>6} {'coll':>5} {'trl_c':>5} "
        f"{'trc_g':>6} {'trl_g':>6} {'alat':>6} {'hitch°':>7} {'mrm':>5} {'ms/fr':>7} {'fr':>5}"
    )
    print()
    print(header)
    print("-" * len(header))
    for scen, planner, m in rows:
        print(
            f"{scen:<10} {planner:<11} "
            f"{m['reached']:>3d}/{m['n']:<2d} {m['collided']:>2d}/{m['n']:<2d} "
            f"{m['trl_coll']:>2d}/{m['n']:<2d} "
            f"{m['trc_gap']:>6.2f} {m['trl_gap']:>6.2f} {m['max_alat']:>6.2f} "
            f"{m['max_hitch']:>7.1f} {m['mrm']:>5.1f} {m['ms']:>7.1f} {m['frames']:>5.1f}"
        )
    print()


def plot_results(
    results: dict[tuple[str, str], TruckRolloutResult],
    rows: list[tuple[str, str, dict]],
    planner_names: list[str],
    path: str,
) -> None:
    aggregate = {(s, p): m for s, p, m in rows}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from figures.style import setup_style

    setup_style()

    scen_names = list(dict.fromkeys(s for s, _ in results))
    fig, axes = plt.subplots(
        len(scen_names), 1, figsize=(10.0, 2.8 * len(scen_names)), squeeze=False,
    )
    palette = {
        "Raw-E2E": "0.45",
        "E2E+MPPI": "tab:blue",
        "E2E+OT-MPC": "tab:red",
    }

    for ax, name in zip(axes[:, 0], scen_names, strict=True):
        scen = TRUCK_SCENARIOS[name]()
        ax.axhline(scen.lane_y_min, color="k", linestyle="--", linewidth=1.0)
        ax.axhline(scen.lane_y_max, color="k", linestyle="--", linewidth=1.0)
        ax.axhline(scen.target_lane_y, color="0.8", linestyle=":", linewidth=0.9)

        vel = scen.resolved_velocities
        for k in range(scen.obstacles.shape[0]):
            c = (float(scen.obstacles[k, 0]), float(scen.obstacles[k, 1]))
            if scen.obstacle_sizes is not None:
                lw = (float(scen.obstacle_sizes[k, 0]), float(scen.obstacle_sizes[k, 1]))
                ax.add_patch(
                    plt.Rectangle(
                        (c[0] - 0.5 * lw[0], c[1] - 0.5 * lw[1]),
                        lw[0], lw[1],
                        color="0.72", zorder=1,
                    )
                )
            else:
                r = float(scen.obstacle_radii[k])
                ax.add_patch(plt.Circle(c, r, color="0.72", zorder=1))
            vx, vy = float(vel[k, 0]), float(vel[k, 1])
            if abs(vx) + abs(vy) > 1e-6:
                ax.annotate(
                    "",
                    xy=(c[0] + 2.0 * vx, c[1] + 2.0 * vy),
                    xytext=c,
                    arrowprops=dict(arrowstyle="->", color="0.35", lw=1.1),
                    zorder=2,
                )

        for pname in planner_names:
            r = results[(name, pname)]
            states = jnp.concatenate([r.states, r.final_state[None]], axis=0)
            m = aggregate[(name, pname)]
            ax.plot(
                states[:, 0], states[:, 1],
                color=palette.get(pname, "tab:green"),
                linewidth=1.8,
                zorder=3,
                label=(
                    f"{pname}: reach {m['reached']}/{m['n']}, "
                    f"coll {m['collided']}/{m['n']}"
                ),
            )

        ax.set_title(f"L4 Truck — {name}")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_xlim(-2.0, scen.goal_x + 4.0)
        ax.set_ylim(scen.lane_y_min - 1.2, scen.lane_y_max + 1.2)
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"figure written to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true", help="skip the figure")
    parser.add_argument("--out", default="results/truck_ot_mpc.png")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=120)
    args = parser.parse_args()

    cfg = TruckPlannerConfig(
        horizon=40,
        n_knots=8,
        scd=SCDConfig(
            n_particles=16,
            n_proposals=192,
            n_iterations=6,
            beta=0.15,
            epsilon=0.05,
            eta=0.5,
            sigma=0.25,
            global_ratio=0.2,
            global_sigma=0.45,
        ),
    )
    planners = {
        "Raw-E2E": RawE2EPriorPlanner(cfg),
        "E2E+MPPI": MPPITruckPostProcessor(cfg),
        "E2E+OT-MPC": OTMPCTruckPostProcessor(cfg),
    }

    results: dict[tuple[str, str], TruckRolloutResult] = {}
    rows: list[tuple[str, str, dict]] = []

    for name, scen_fn in TRUCK_SCENARIOS.items():
        scen = scen_fn()
        for pname, planner in planners.items():
            run_truck_closed_loop(planner, scen, jax.random.key(args.seed), max_frames=1)
            outcomes = [
                run_truck_closed_loop(
                    planner, scen, jax.random.key(args.seed + offset),
                    max_frames=args.max_frames,
                )
                for offset in range(args.n_seeds)
            ]
            results[(name, pname)] = outcomes[0]
            rows.append((name, pname, summarize(outcomes)))

    print_table(rows)
    if not args.no_plot:
        plot_results(results, rows, list(planners.keys()), args.out)


if __name__ == "__main__":
    main()

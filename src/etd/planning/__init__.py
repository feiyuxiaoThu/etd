"""Planning primitives: 2D vehicle model, planning target, and OT-MPC / MPPI.

Public surface::

    Scenario                 — closed-loop problem (start, goal, obstacles, weights)
    VehicleModel             — kinematic bicycle model
    VehiclePlanningTarget    — cost-as-target over normalized control sequences
    obstacle_gaps            — signed vehicle/obstacle clearance
    PlannerConfig            — shared planner hyperparameters
    OTMPCPlanner             — ETD (score-free + Sinkhorn + categorical) MPC
    MPPIPlanner              — MPPI baseline with the same interface
    run_closed_loop          — closed-loop driver returning a RolloutResult
"""

from etd.planning.ot_mpc import (
    MPPIPlanner,
    OTMPCPlanner,
    PlannerConfig,
    PlannerState,
    RolloutResult,
    run_closed_loop,
)
from etd.planning.vehicle import (
    Scenario,
    VehicleModel,
    VehiclePlanningTarget,
    obstacle_gaps,
)

__all__ = [
    "MPPIPlanner",
    "OTMPCPlanner",
    "PlannerConfig",
    "PlannerState",
    "RolloutResult",
    "Scenario",
    "VehicleModel",
    "VehiclePlanningTarget",
    "obstacle_gaps",
    "run_closed_loop",
]

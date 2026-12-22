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
from etd.planning.scd import (
    SCDConfig,
    decode_knots,
    fit_knots,
    make_bspline_basis,
    scd_coupling_and_update,
    scd_step,
)
from etd.planning.scenarios import (
    SCENARIOS,
    dense_clutter_scenario,
    dynamic_crossing_scenario,
    multi_scenario,
    narrow_corridor_scenario,
    symmetric_scenario,
)
from etd.planning.truck import (
    TRUCK_SCENARIOS,
    MPPITruckPostProcessor,
    OTMPCTruckPostProcessor,
    RawE2EPriorPlanner,
    TruckModel,
    TruckPlannerConfig,
    TruckPlannerState,
    TruckRolloutResult,
    TruckScenario,
    generate_e2e_truck_priors,
    mrm_brake_knots,
    run_truck_closed_loop,
    waypoints_to_knots,
    wrap_angle,
)
from etd.planning.vehicle import (
    Scenario,
    VehicleModel,
    VehiclePlanningTarget,
    obstacle_gaps,
)

__all__ = [
    "MPPIPlanner",
    "MPPITruckPostProcessor",
    "OTMPCPlanner",
    "OTMPCTruckPostProcessor",
    "PlannerConfig",
    "PlannerState",
    "RawE2EPriorPlanner",
    "RolloutResult",
    "SCDConfig",
    "SCENARIOS",
    "Scenario",
    "TRUCK_SCENARIOS",
    "TruckModel",
    "TruckPlannerConfig",
    "TruckPlannerState",
    "TruckRolloutResult",
    "TruckScenario",
    "VehicleModel",
    "VehiclePlanningTarget",
    "decode_knots",
    "dense_clutter_scenario",
    "dynamic_crossing_scenario",
    "fit_knots",
    "generate_e2e_truck_priors",
    "make_bspline_basis",
    "mrm_brake_knots",
    "multi_scenario",
    "narrow_corridor_scenario",
    "obstacle_gaps",
    "run_closed_loop",
    "run_truck_closed_loop",
    "scd_coupling_and_update",
    "scd_step",
    "symmetric_scenario",
    "waypoints_to_knots",
    "wrap_angle",
]

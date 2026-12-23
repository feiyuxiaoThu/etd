#pragma once

#include <vector>
#include "otmpc/bspline.hpp"
#include "otmpc/types.hpp"

namespace otmpc {

// Single-step 7D articulated tractor-trailer RK4 dynamics on CPU.
EgoState7D StepStateCPU(const EgoState7D& s, float u0, float u1,
                        const VehicleParams& params);

// Roll out a decoded control sequence (horizon * 2) into TrajectoryPoints on CPU.
std::vector<TrajectoryPoint> RolloutTrajectoryCPU(
    const EgoState7D& start, const float* controls_h2, int horizon,
    const VehicleParams& params);

// Filter LiDAR OBBs that interpenetrate ego's 8-disc envelope at t=0.
int FilterEgoSelfObstaclesCPU(const EgoState7D& ego, const VehicleParams& params,
                              std::vector<ObstacleOBB>& obstacles);

// Convert arbitrary E2E prior trajectories (FlowDrive 8x0.5s, DrivoR 6x8x0.5s,
// PlanTF 50x0.1s) + 5 rule-based safety priors into B-spline knots on CPU (<0.2 ms).
// Returns flattened priors (num_priors * 2 * n_knots) and deterministic MRM knot.
void BuildPriorsCPU(const FrameInput& frame, const VehicleParams& params,
                    const BSplineBasis& basis,
                    std::vector<float>& priors_flat_out,
                    int& num_priors_out,
                    std::vector<float>& mrm_knot_out);

}  // namespace otmpc

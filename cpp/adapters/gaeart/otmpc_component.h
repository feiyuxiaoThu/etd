#pragma once

#include <fstream>
#include <memory>
#include <mutex>

#include "gaea/component/component.h"
#include "gaea/gaea.h"
#include "otmpc/hitch_observer.hpp"
#include "otmpc/solver.hpp"
#include "rina_messages/msgs/localization/global_pose.pb.h"
#include "rina_messages/msgs/mlp/e2e_planning_debug.pb.h"
#include "rina_messages/msgs/perception/perception_obstacle.pb.h"
#include "rina_messages/msgs/planner/planner.pb.h"
#include "rina_messages/msgs/planning/planning.pb.h"

namespace otmpc {

// GaeaRT/CyberRT onboard Unified Safety Guarantee Component for L4 Truck.
// Triggered by /hirain/perception/lidar_tracking_obstacles (PerceptionObstacles),
// fuses GlobalPose + multi-upstream E2E priors (one-stage Diffusion on
// /hirain/planner/trajectories AND two-stage FlowDrive GuardModel on
// /hirain/flowdrive/planner/trajectories, with automatic staleness fallback to
// rule-only mode), runs GPU-accelerated 8-disc articulated truck OT-MPC (~2 ms),
// and publishes rina::planner::PlannerModelResult to the backend Selector.
class OTMPCComponent final
    : public rina::gaea::Component<rina::perception::PerceptionObstacles> {
 public:
  bool Init() override;
  bool Proc(const std::shared_ptr<rina::perception::PerceptionObstacles>& od_msg) override;

 private:
  void OnGlobalPose(const std::shared_ptr<rina::localization::GlobalPose>& pose_msg);
  void OnPrimaryE2E(const std::shared_ptr<rina::planner::PlannerModelResult>& msg);
  void OnGuardE2E(const std::shared_ptr<rina::planner::PlannerModelResult>& msg);
  void OnAgentPrediction(const std::shared_ptr<rina::mlp::PlanningModelResult>& msg);

  std::unique_ptr<TruckOTMPCSolver> solver_;
  TrailerHitchObserver hitch_observer_;

  std::shared_ptr<rina::gaea::Reader<rina::localization::GlobalPose>> pose_reader_;
  std::shared_ptr<rina::gaea::Reader<rina::planner::PlannerModelResult>> primary_e2e_reader_;
  std::shared_ptr<rina::gaea::Reader<rina::planner::PlannerModelResult>> guard_e2e_reader_;
  std::shared_ptr<rina::gaea::Reader<rina::mlp::PlanningModelResult>> agent_pred_reader_;
  std::shared_ptr<rina::gaea::Writer<rina::planning::ADCTrajectory>> adc_traj_writer_;
  std::shared_ptr<rina::gaea::Writer<rina::planner::PlannerModelResult>> traj_writer_;

  std::mutex state_mutex_;
  std::shared_ptr<rina::localization::GlobalPose> latest_pose_;
  std::shared_ptr<rina::planner::PlannerModelResult> latest_primary_e2e_;
  std::shared_ptr<rina::planner::PlannerModelResult> latest_guard_e2e_;
  std::shared_ptr<rina::mlp::PlanningModelResult> latest_agent_pred_;
  double last_diag_ts_ = -1.0;
  std::ofstream diag_csv_;
  uint64_t frame_seq_ = 0;
};

GAEA_REGISTER_COMPONENT(OTMPCComponent)

}  // namespace otmpc

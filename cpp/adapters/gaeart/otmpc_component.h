#pragma once

#include <memory>
#include <mutex>

#include "gaea/component/component.h"
#include "gaea/gaea.h"
#include "otmpc/hitch_observer.hpp"
#include "otmpc/solver.hpp"
#include "rina_messages/msgs/localization/global_pose.pb.h"
#include "rina_messages/msgs/perception/perception_obstacle.pb.h"
#include "rina_messages/msgs/planner/planner.pb.h"

namespace otmpc {

// GaeaRT/CyberRT onboard Component sitting downstream of FlowDrive GuardModel.
// Triggered by /hirain/perception/lidar_tracking_obstacles (PerceptionObstacles),
// fuses GlobalPose + FlowDrive PlannerModelResult (+ TrailerHitchObserver),
// runs GPU-accelerated articulated truck OT-MPC (~3 ms), and publishes
// rina::planner::PlannerModelResult to the vehicle Selector / Control node.
class OTMPCComponent final
    : public rina::gaea::Component<rina::perception::PerceptionObstacles> {
 public:
  bool Init() override;
  bool Proc(const std::shared_ptr<rina::perception::PerceptionObstacles>& od_msg) override;

 private:
  void OnGlobalPose(const std::shared_ptr<rina::localization::GlobalPose>& pose_msg);
  void OnE2ETrajectories(const std::shared_ptr<rina::planner::PlannerModelResult>& e2e_msg);

  std::unique_ptr<TruckOTMPCSolver> solver_;
  TrailerHitchObserver hitch_observer_;

  std::shared_ptr<rina::gaea::Reader<rina::localization::GlobalPose>> pose_reader_;
  std::shared_ptr<rina::gaea::Reader<rina::planner::PlannerModelResult>> e2e_reader_;
  std::shared_ptr<rina::gaea::Writer<rina::planner::PlannerModelResult>> traj_writer_;

  std::mutex state_mutex_;
  std::shared_ptr<rina::localization::GlobalPose> latest_pose_;
  std::shared_ptr<rina::planner::PlannerModelResult> latest_e2e_;
  double last_diag_ts_ = -1.0;
};

GAEA_REGISTER_COMPONENT(OTMPCComponent)

}  // namespace otmpc

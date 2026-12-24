#include "otmpc_component.h"

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <algorithm>
#include <cmath>
#include <string>

#include "otmpc/yaml_loader.hpp"

DEFINE_string(otmpc_output_channel,
              "/hirain/otmpc/planner/trajectories",
              "Output PlannerModelResult topic for backend Selector / Control");
DEFINE_string(otmpc_global_pose_channel,
              "/hirain/localization/global_pose",
              "GlobalPose input topic");
DEFINE_string(otmpc_primary_e2e_channel,
              "/hirain/planner/trajectories",
              "Primary one-stage Diffusion E2E trajectories topic (empty to disable)");
DEFINE_string(otmpc_guard_e2e_channel,
              "/hirain/flowdrive/planner/trajectories",
              "Secondary two-stage FlowDrive GuardModel trajectories topic (empty to disable)");
DEFINE_double(otmpc_e2e_max_age_s, 0.5,
              "Max allowed timestamp staleness [s] before ignoring an upstream E2E model");
DEFINE_string(otmpc_vehicle_param_yaml,
              "",
              "Optional path to robotruck vehicle_param.yaml");
DEFINE_int32(otmpc_pending_queue_size, 200,
             "GaeaRT reader pending_queue_size");
DEFINE_int32(otmpc_n_particles, 12, "SCD tracked particle count N");
DEFINE_int32(otmpc_n_proposals, 128, "SCD parallel GPU proposals M per iteration");
DEFINE_int32(otmpc_n_iterations, 4, "SCD coordinate-descent rounds K per frame");
DEFINE_double(otmpc_lane_half_width, 3.25, "Drivable corridor half-width [m]");
DEFINE_bool(otmpc_filter_ego_self_obstacles, true,
            "Filter LiDAR OBBs overlapping ego 8-disc envelope at t=0");

namespace otmpc {

namespace {

float ExtractYawFromPose(const rina::localization::GlobalPose& pose) {
  const auto& q = pose.orientation();
  const double n2 = q.qx() * q.qx() + q.qy() * q.qy() +
                    q.qz() * q.qz() + q.qw() * q.qw();
  if (n2 > 1e-6) {
    return static_cast<float>(std::atan2(
        2.0 * (q.qw() * q.qz() + q.qx() * q.qy()),
        1.0 - 2.0 * (q.qy() * q.qy() + q.qz() * q.qz())));
  }
  double h = pose.heading();
  if (std::abs(h) > 6.283185307179586) h *= 3.141592653589793 / 180.0;
  return wrap_angle(static_cast<float>(h));
}

}  // namespace

bool OTMPCComponent::Init() {
  VehicleParams vparams = VehicleParams::Robotruck49t();
  if (!FLAGS_otmpc_vehicle_param_yaml.empty()) {
    std::string err;
    if (!LoadVehicleParamsFromYaml(FLAGS_otmpc_vehicle_param_yaml, &vparams, &err)) {
      AWARN << "[OTMPCComponent] " << err << " — falling back to Robotruck49t defaults";
    }
  }

  SCDConfig scd;
  scd.n_particles = FLAGS_otmpc_n_particles;
  scd.n_proposals = FLAGS_otmpc_n_proposals;
  scd.n_iterations = FLAGS_otmpc_n_iterations;
  solver_ = std::make_unique<TruckOTMPCSolver>(vparams, scd);

  TrailerHitchObserver::Config hcfg;
  hcfg.trailer_wheelbase = vparams.trailer_wheelbase;
  hcfg.hitch_offset = vparams.hitch_offset;
  hitch_observer_ = TrailerHitchObserver(hcfg);

  const uint32_t qsize = static_cast<uint32_t>(std::max(1, FLAGS_otmpc_pending_queue_size));

  rina::gaea::ReaderConfig pose_cfg;
  pose_cfg.channel_name = FLAGS_otmpc_global_pose_channel;
  pose_cfg.pending_queue_size = qsize;
  pose_reader_ = node_->CreateReader<rina::localization::GlobalPose>(
      pose_cfg, [this](const std::shared_ptr<rina::localization::GlobalPose>& msg) {
        this->OnGlobalPose(msg);
      });

  if (!FLAGS_otmpc_primary_e2e_channel.empty()) {
    rina::gaea::ReaderConfig p_cfg;
    p_cfg.channel_name = FLAGS_otmpc_primary_e2e_channel;
    p_cfg.pending_queue_size = qsize;
    primary_e2e_reader_ = node_->CreateReader<rina::planner::PlannerModelResult>(
        p_cfg, [this](const std::shared_ptr<rina::planner::PlannerModelResult>& msg) {
          this->OnPrimaryE2E(msg);
        });
  }

  if (!FLAGS_otmpc_guard_e2e_channel.empty()) {
    rina::gaea::ReaderConfig g_cfg;
    g_cfg.channel_name = FLAGS_otmpc_guard_e2e_channel;
    g_cfg.pending_queue_size = qsize;
    guard_e2e_reader_ = node_->CreateReader<rina::planner::PlannerModelResult>(
        g_cfg, [this](const std::shared_ptr<rina::planner::PlannerModelResult>& msg) {
          this->OnGuardE2E(msg);
        });
  }

  traj_writer_ = node_->CreateWriter<rina::planner::PlannerModelResult>(
      FLAGS_otmpc_output_channel);

  AINFO << "[OTMPCComponent] Initialized unified safety layer -> "
        << FLAGS_otmpc_output_channel
        << " (primary=" << FLAGS_otmpc_primary_e2e_channel
        << ", guard=" << FLAGS_otmpc_guard_e2e_channel
        << ", M=" << scd.n_proposals << ", K=" << scd.n_iterations << ")";
  return true;
}

void OTMPCComponent::OnGlobalPose(
    const std::shared_ptr<rina::localization::GlobalPose>& pose_msg) {
  std::lock_guard<std::mutex> lock(state_mutex_);
  latest_pose_ = pose_msg;
}

void OTMPCComponent::OnPrimaryE2E(
    const std::shared_ptr<rina::planner::PlannerModelResult>& msg) {
  std::lock_guard<std::mutex> lock(state_mutex_);
  latest_primary_e2e_ = msg;
}

void OTMPCComponent::OnGuardE2E(
    const std::shared_ptr<rina::planner::PlannerModelResult>& msg) {
  std::lock_guard<std::mutex> lock(state_mutex_);
  latest_guard_e2e_ = msg;
}

bool OTMPCComponent::Proc(
    const std::shared_ptr<rina::perception::PerceptionObstacles>& od_msg) {
  if (!od_msg || !solver_) return false;

  std::shared_ptr<rina::localization::GlobalPose> pose_snap;
  std::shared_ptr<rina::planner::PlannerModelResult> primary_snap;
  std::shared_ptr<rina::planner::PlannerModelResult> guard_snap;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    pose_snap = latest_pose_;
    primary_snap = latest_primary_e2e_;
    guard_snap = latest_guard_e2e_;
  }

  const double ts = od_msg->header().has_measurement_time()
                        ? od_msg->header().measurement_time()
                        : od_msg->header().timestamp_sec();

  FrameInput input;
  input.lane_half_width = static_cast<float>(FLAGS_otmpc_lane_half_width);
  input.filter_ego_self_obstacles = FLAGS_otmpc_filter_ego_self_obstacles;

  float v0 = 0.0f;
  float ax0 = 0.0f;
  float hitch_rad = 0.0f;
  if (pose_snap) {
    const float yaw_enu = ExtractYawFromPose(*pose_snap);
    v0 = static_cast<float>(std::hypot(
        pose_snap->linear_velocity().x(), pose_snap->linear_velocity().y()));
    ax0 = std::clamp(static_cast<float>(pose_snap->linear_acceleration_vrf().x()),
                     solver_->params().a_min, solver_->params().a_max);
    // Pure RK4 propagation when LiDAR trailer angle channel is not subscribed
    hitch_rad = hitch_observer_.Update(ts, yaw_enu, v0, 0.0f, 0);
  }
  input.ego = {0.0f, 0.0f, 0.0f, v0, ax0, 0.0f, -hitch_rad};
  input.cruise_speed = v0;

  // Ingest fresh multimodal priors from BOTH one-stage Diffusion and two-stage GuardModel
  auto ingest_e2e = [&](const std::shared_ptr<rina::planner::PlannerModelResult>& snap,
                        int max_modes) -> int {
    if (!snap || snap->trajectories_size() == 0) return 0;
    const double msg_ts = snap->header().timestamp_sec();
    if (msg_ts > 0.0 && ts > 0.0 && std::abs(ts - msg_ts) > FLAGS_otmpc_e2e_max_age_s) {
      return 0;  // Stale upstream model -> skip
    }
    int added = 0;
    const int n_modes = std::min(snap->trajectories_size(), max_modes);
    for (int m = 0; m < n_modes; ++m) {
      const auto& src = snap->trajectories(m);
      if (src.points_size() < 2) continue;
      E2EPriorTrajectory prior;
      prior.points.reserve(src.points_size());
      prior.rel_times_s.reserve(src.points_size());
      for (int j = 0; j < src.points_size(); ++j) {
        const auto& tp = src.points(j);
        prior.points.push_back({
            static_cast<float>(tp.point().x()),
            static_cast<float>(tp.point().y()),
            static_cast<float>(tp.point().theta()),
            static_cast<float>(tp.v()),
        });
        const float rt = (tp.relative_time() > 1e-4)
                             ? static_cast<float>(tp.relative_time())
                             : 0.5f * static_cast<float>(j + 1);
        prior.rel_times_s.push_back(rt);
        if (m == 0) {
          input.cruise_speed = std::max(input.cruise_speed, static_cast<float>(tp.v()));
        }
      }
      input.e2e_priors.push_back(std::move(prior));
      ++added;
    }
    return added;
  };
  const int n_diff_priors = ingest_e2e(primary_snap, 6);
  const int n_guard_priors = ingest_e2e(guard_snap, 4);

  // Ingest tracked obstacles (base_link OBBs, sorted by distance, capped at kMaxObstacles)
  input.obstacles.reserve(od_msg->perception_obstacles_size());
  for (const auto& po : od_msg->perception_obstacles()) {
    const float ox = static_cast<float>(po.position().x());
    const float oy = static_cast<float>(po.position().y());
    if (std::hypot(ox, oy) > 85.0f) continue;
    ObstacleOBB o;
    o.x = ox;
    o.y = oy;
    o.vx = static_cast<float>(po.velocity().x());
    o.vy = static_cast<float>(po.velocity().y());
    o.yaw = static_cast<float>(po.theta());
    o.length = std::max(static_cast<float>(po.length()), 0.3f);
    o.width = std::max(static_cast<float>(po.width()), 0.3f);
    input.obstacles.push_back(o);
  }
  if (static_cast<int>(input.obstacles.size()) > kMaxObstacles) {
    std::partial_sort(
        input.obstacles.begin(), input.obstacles.begin() + kMaxObstacles,
        input.obstacles.end(),
        [](const ObstacleOBB& a, const ObstacleOBB& b) {
          return (a.x * a.x + a.y * a.y) < (b.x * b.x + b.y * b.y);
        });
    input.obstacles.resize(kMaxObstacles);
  }

  const PlanResult out = solver_->Plan(input);

  if (last_diag_ts_ < 0.0 || ts - last_diag_ts_ >= 1.0 || ts < last_diag_ts_) {
    last_diag_ts_ = ts;
    AINFO << "[OTMPCComponent] elapsed_ms=" << out.elapsed_ms
          << " mrm=" << out.mrm_triggered
          << " cost=" << out.best_cost
          << " priors(diff=" << n_diff_priors << ",guard=" << n_guard_priors << ")"
          << " obs=" << input.obstacles.size()
          << " hitch_deg=" << (hitch_rad * 180.0f / 3.14159265f);
  }

  auto msg_out = std::make_shared<rina::planner::PlannerModelResult>();
  msg_out->mutable_header()->set_timestamp_sec(ts);
  msg_out->mutable_header()->set_module_name("otmpc_truck_planner");
  msg_out->set_selected_mode(0);

  auto* traj_pb = msg_out->add_trajectories();
  traj_pb->set_score(out.mrm_triggered ? 0.1 : 1.0);
  traj_pb->set_mode(rina::planner::TRAJECTORY_MODE_GENERAL);
  for (const auto& pt : out.trajectory) {
    auto* tp = traj_pb->add_points();
    tp->mutable_point()->set_x(pt.x);
    tp->mutable_point()->set_y(pt.y);
    tp->mutable_point()->set_theta(pt.yaw);
    tp->set_v(pt.v);
    tp->set_relative_time(pt.t);
  }

  if (traj_writer_) {
    traj_writer_->Write(msg_out);
  }
  return true;
}

}  // namespace otmpc

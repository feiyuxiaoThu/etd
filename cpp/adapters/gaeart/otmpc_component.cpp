#include "otmpc_component.h"

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <string>
#include <unordered_map>

#include "otmpc/yaml_loader.hpp"

DEFINE_string(otmpc_adc_output_channel,
              "/hirain/otmpc/planning/trajectory",
              "Primary ENU ADCTrajectory output for safety_manager (iLQR drop-in replacement)");
DEFINE_string(otmpc_output_channel,
              "/hirain/otmpc/planner/trajectories",
              "Optional ego-local PlannerModelResult debug/viz topic");
DEFINE_string(otmpc_global_pose_channel,
              "/hirain/localization/global_pose",
              "GlobalPose input topic");
DEFINE_string(otmpc_primary_e2e_channel,
              "/hirain/planner/trajectories",
              "Primary one-stage Diffusion E2E trajectories topic (empty to disable)");
DEFINE_string(otmpc_guard_e2e_channel,
              "/hirain/flowdrive/planner/trajectories",
              "Secondary two-stage FlowDrive GuardModel trajectories topic (empty to disable)");
DEFINE_string(otmpc_agent_pred_channel,
              "/hirain/planning/agent_prediction_debug",
              "Optional upstream agent future trajectory prediction topic (empty to disable)");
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
DEFINE_string(otmpc_diag_csv_path,
              "",
              "Optional per-frame CSV diagnostic log path for offline triage/research");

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

  const char* disable_pred_env = std::getenv("OTMPC_DISABLE_AGENT_PRED");
  const bool pred_disabled = (disable_pred_env && disable_pred_env[0] == '1');
  if (!FLAGS_otmpc_agent_pred_channel.empty() && !pred_disabled) {
    rina::gaea::ReaderConfig ap_cfg;
    ap_cfg.channel_name = FLAGS_otmpc_agent_pred_channel;
    ap_cfg.pending_queue_size = qsize;
    agent_pred_reader_ = node_->CreateReader<rina::mlp::PlanningModelResult>(
        ap_cfg, [this](const std::shared_ptr<rina::mlp::PlanningModelResult>& msg) {
          this->OnAgentPrediction(msg);
        });
  }

  if (!FLAGS_otmpc_adc_output_channel.empty()) {
    adc_traj_writer_ = node_->CreateWriter<rina::planning::ADCTrajectory>(
        FLAGS_otmpc_adc_output_channel);
  }
  if (!FLAGS_otmpc_output_channel.empty()) {
    traj_writer_ = node_->CreateWriter<rina::planner::PlannerModelResult>(
        FLAGS_otmpc_output_channel);
  }

  if (!FLAGS_otmpc_diag_csv_path.empty()) {
    diag_csv_.open(FLAGS_otmpc_diag_csv_path, std::ios::out | std::ios::trunc);
    if (diag_csv_.is_open()) {
      diag_csv_ << "seq,ts,elapsed_ms,mrm,cost,v0,hitch_deg,n_obs,pred_matched,"
                   "n_diff,n_guard,trc_gap_m,trl_gap_m,max_hitch_deg,max_alat,"
                   "max_dkappa,path_len_m,pred_vs_cv_max_dev_m\n";
      diag_csv_.flush();
    }
  }

  AINFO << "[OTMPCComponent] Initialized unified safety layer (iLQR replacement) -> "
        << FLAGS_otmpc_adc_output_channel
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

void OTMPCComponent::OnAgentPrediction(
    const std::shared_ptr<rina::mlp::PlanningModelResult>& msg) {
  std::lock_guard<std::mutex> lock(state_mutex_);
  latest_agent_pred_ = msg;
}

bool OTMPCComponent::Proc(
    const std::shared_ptr<rina::perception::PerceptionObstacles>& od_msg) {
  if (!od_msg || !solver_) return false;

  std::shared_ptr<rina::localization::GlobalPose> pose_snap;
  std::shared_ptr<rina::planner::PlannerModelResult> primary_snap;
  std::shared_ptr<rina::planner::PlannerModelResult> guard_snap;
  std::shared_ptr<rina::mlp::PlanningModelResult> agent_pred_snap;
  {
    std::lock_guard<std::mutex> lock(state_mutex_);
    pose_snap = latest_pose_;
    primary_snap = latest_primary_e2e_;
    guard_snap = latest_guard_e2e_;
    agent_pred_snap = latest_agent_pred_;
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
  double ego_x_enu = 0.0;
  double ego_y_enu = 0.0;
  double ego_z_enu = 0.0;
  float yaw_enu = 0.0f;
  if (pose_snap) {
    ego_x_enu = pose_snap->position_enu().x();
    ego_y_enu = pose_snap->position_enu().y();
    ego_z_enu = pose_snap->position_enu().z();
    yaw_enu = ExtractYawFromPose(*pose_snap);
    v0 = static_cast<float>(std::hypot(
        pose_snap->linear_velocity().x(), pose_snap->linear_velocity().y()));
    ax0 = std::clamp(static_cast<float>(pose_snap->linear_acceleration_vrf().x()),
                     solver_->params().a_min, solver_->params().a_max);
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

  // Build track_id -> ENU future_tracklet lookup map when agent predictions are fresh
  std::unordered_map<int32_t, const rina::mlp::AgentTracklet*> pred_by_id;
  if (pose_snap && agent_pred_snap && agent_pred_snap->agents_prediction_size() > 0) {
    const double ap_ts = agent_pred_snap->header().has_measurement_time()
                             ? agent_pred_snap->header().measurement_time()
                             : agent_pred_snap->header().timestamp_sec();
    if (ap_ts <= 0.0 || ts <= 0.0 || std::abs(ts - ap_ts) <= FLAGS_otmpc_e2e_max_age_s) {
      for (int i = 0; i < agent_pred_snap->agents_prediction_size(); ++i) {
        const auto& ag = agent_pred_snap->agents_prediction(i);
        if (ag.has_track_id() && ag.future_tracklet_size() >= 2) {
          pred_by_id[ag.track_id()] = &ag;
        }
      }
    }
  }

  // Ingest tracked obstacles (base_link OBBs, sorted by distance, capped at kMaxObstacles)
  struct IndexedObs {
    int32_t id;
    ObstacleOBB obb;
  };
  std::vector<IndexedObs> raw_obs;
  raw_obs.reserve(od_msg->perception_obstacles_size());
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
    raw_obs.push_back({po.id(), o});
  }
  if (static_cast<int>(raw_obs.size()) > kMaxObstacles) {
    std::partial_sort(
        raw_obs.begin(), raw_obs.begin() + kMaxObstacles, raw_obs.end(),
        [](const IndexedObs& a, const IndexedObs& b) {
          return (a.obb.x * a.obb.x + a.obb.y * a.obb.y) <
                 (b.obb.x * b.obb.x + b.obb.y * b.obb.y);
        });
    raw_obs.resize(kMaxObstacles);
  }

  const int n_obs = static_cast<int>(raw_obs.size());
  const int horizon = solver_->config().horizon;
  input.obstacles.resize(n_obs);
  int pred_matched = 0;
  if (!pred_by_id.empty() && n_obs > 0) {
    input.obs_has_pred.assign(n_obs, 0);
    input.obs_pred_trajs.resize(n_obs * horizon);
  }
  const double c_inv = std::cos(static_cast<double>(yaw_enu));
  const double s_inv = std::sin(static_cast<double>(yaw_enu));
  float pred_vs_cv_max_dev_m = 0.0f;

  for (int k = 0; k < n_obs; ++k) {
    input.obstacles[k] = raw_obs[k].obb;
    auto it = pred_by_id.find(raw_obs[k].id);
    if (it != pred_by_id.end()) {
      const auto* ag = it->second;
      const int n_ft = ag->future_tracklet_size();
      input.obs_has_pred[k] = 1;
      ++pred_matched;
      const double f0_x = ag->future_tracklet(0).x();
      const double f0_y = ag->future_tracklet(0).y();
      float prev_lx = raw_obs[k].obb.x;
      float prev_ly = raw_obs[k].obb.y;
      float prev_yaw = raw_obs[k].obb.yaw;
      for (int t = 0; t < horizon; ++t) {
        // Anchor neural displacement (ft[t+1] - ft[0]) to live base_link obstacle at t=0,
        // eliminating ~1.3m latency / reference-frame offset between ENU pred and live OBB.
        const int src_i = std::min(t + 1, n_ft - 1);
        const double dx_e = ag->future_tracklet(src_i).x() - f0_x;
        const double dy_e = ag->future_tracklet(src_i).y() - f0_y;
        const float lx = raw_obs[k].obb.x + static_cast<float>(c_inv * dx_e + s_inv * dy_e);
        const float ly = raw_obs[k].obb.y + static_cast<float>(-s_inv * dx_e + c_inv * dy_e);
        const float step_dx = lx - prev_lx;
        const float step_dy = ly - prev_ly;
        const float lyaw = (std::hypot(step_dx, step_dy) > 0.05f)
                               ? std::atan2(step_dy, step_dx)
                               : prev_yaw;
        input.obs_pred_trajs[k * horizon + t] = {lx, ly, lyaw};
        const float t_sec = static_cast<float>(t + 1) * solver_->params().dt;
        const float cv_x = raw_obs[k].obb.x + t_sec * raw_obs[k].obb.vx;
        const float cv_y = raw_obs[k].obb.y + t_sec * raw_obs[k].obb.vy;
        pred_vs_cv_max_dev_m =
            std::max(pred_vs_cv_max_dev_m, std::hypot(lx - cv_x, ly - cv_y));
        prev_lx = lx;
        prev_ly = ly;
        prev_yaw = lyaw;
      }
    }
  }

  const PlanResult out = solver_->Plan(input);
  ++frame_seq_;

  if (diag_csv_.is_open()) {
    diag_csv_ << frame_seq_ << "," << std::fixed << std::setprecision(3) << ts << ","
              << std::setprecision(2) << out.elapsed_ms << ","
              << static_cast<int>(out.mrm_triggered) << "," << out.best_cost << ","
              << v0 << "," << (hitch_rad * 57.2957795f) << ","
              << input.obstacles.size() << "," << pred_matched << ","
              << n_diff_priors << "," << n_guard_priors << ","
              << (out.min_tractor_gap_m > 999.0f ? 999.0f : out.min_tractor_gap_m) << ","
              << (out.min_trailer_gap_m > 999.0f ? 999.0f : out.min_trailer_gap_m) << ","
              << out.max_hitch_deg << "," << out.max_lat_accel_mps2 << ","
              << std::setprecision(4) << out.max_delta_kappa << ","
              << std::setprecision(2) << out.path_length_m << ","
              << pred_vs_cv_max_dev_m << "\n";
    if ((frame_seq_ % 10) == 0) diag_csv_.flush();
  }

  if (last_diag_ts_ < 0.0 || ts - last_diag_ts_ >= 1.0 || ts < last_diag_ts_) {
    last_diag_ts_ = ts;
    AINFO << "[OTMPCComponent] elapsed_ms=" << out.elapsed_ms
          << " mrm=" << out.mrm_triggered
          << " cost=" << out.best_cost
          << " priors(diff=" << n_diff_priors << ",guard=" << n_guard_priors << ")"
          << " obs=" << input.obstacles.size()
          << " pred=" << pred_matched << "/" << input.obstacles.size()
          << " trc_gap=" << out.min_tractor_gap_m
          << " trl_gap=" << out.min_trailer_gap_m
          << " pred_cv_dev=" << pred_vs_cv_max_dev_m
          << " hitch_deg=" << (hitch_rad * 57.2957795f);
  }

  // 1. Publish ENU rina::planning::ADCTrajectory for safety_manager (iLQR drop-in)
  if (adc_traj_writer_ && !out.trajectory.empty()) {
    auto adc_out = std::make_shared<rina::planning::ADCTrajectory>();
    adc_out->mutable_header()->set_timestamp_sec(ts);
    adc_out->mutable_header()->set_module_name("otmpc_planning");
    adc_out->set_is_replan(true);

    const double c_e = std::cos(static_cast<double>(yaw_enu));
    const double s_e = std::sin(static_cast<double>(yaw_enu));

    // Build dense 0.02s near-field (0..1.0s) + 0.1s far-field (1.1..4.0s) points
    // matching iLQR ADCTrajectory spacing expected by safety_manager & control.
    auto append_pt = [&](double rel_t, double lx, double ly, double lyaw,
                         double kappa, double v, double a, double& cum_s,
                         double& prev_x, double& prev_y, bool first) {
      const double wx = ego_x_enu + c_e * lx - s_e * ly;
      const double wy = ego_y_enu + s_e * lx + c_e * ly;
      if (!first) cum_s += std::hypot(wx - prev_x, wy - prev_y);
      prev_x = wx;
      prev_y = wy;
      auto* tp = adc_out->add_trajectory_point();
      auto* pp = tp->mutable_path_point();
      pp->set_x(wx);
      pp->set_y(wy);
      pp->set_z(ego_z_enu);
      pp->set_theta(static_cast<double>(wrap_angle(yaw_enu + static_cast<float>(lyaw))));
      pp->set_kappa(kappa);
      pp->set_s(cum_s);
      tp->set_v(v);
      tp->set_a(a);
      tp->set_relative_time(rel_t);
    };

    double cum_s = 0.0, px_w = ego_x_enu, py_w = ego_y_enu;
    // t = 0 anchor at current ego pose
    append_pt(0.0, 0.0, 0.0, 0.0, 0.0, v0, ax0, cum_s, px_w, py_w, true);

    const auto& tr = out.trajectory;
    for (size_t i = 0; i < tr.size(); ++i) {
      const double t_lo = (i == 0) ? 0.0 : static_cast<double>(tr[i - 1].t);
      const double x_lo = (i == 0) ? 0.0 : static_cast<double>(tr[i - 1].x);
      const double y_lo = (i == 0) ? 0.0 : static_cast<double>(tr[i - 1].y);
      const double th_lo = (i == 0) ? 0.0 : static_cast<double>(tr[i - 1].yaw);
      const double k_lo = (i == 0) ? 0.0 : static_cast<double>(tr[i - 1].kappa);
      const double v_lo = (i == 0) ? static_cast<double>(v0) : static_cast<double>(tr[i - 1].v);
      const double a_lo = (i == 0) ? static_cast<double>(ax0) : static_cast<double>(tr[i - 1].a);

      const double t_hi = static_cast<double>(tr[i].t);
      const int sub = (i < 10) ? 5 : 1;  // 0.02s for first 1.0s, 0.1s thereafter -> 81 pts
      for (int k = 1; k <= sub; ++k) {
        const double f = static_cast<double>(k) / static_cast<double>(sub);
        const double dyaw = static_cast<double>(
            wrap_angle(tr[i].yaw - static_cast<float>(th_lo)));
        append_pt(
            t_lo + f * (t_hi - t_lo),
            x_lo + f * (tr[i].x - x_lo),
            y_lo + f * (tr[i].y - y_lo),
            th_lo + f * dyaw,
            k_lo + f * (tr[i].kappa - k_lo),
            v_lo + f * (tr[i].v - v_lo),
            a_lo + f * (tr[i].a - a_lo),
            cum_s, px_w, py_w, false);
      }
    }
    adc_out->set_total_path_length(cum_s);
    adc_out->set_total_path_time(tr.back().t);
    adc_traj_writer_->Write(adc_out);
  }

  // 2. Optional Ego-Local PlannerModelResult debug/viz output
  if (traj_writer_) {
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
    traj_writer_->Write(msg_out);
  }
  return true;
}

}  // namespace otmpc

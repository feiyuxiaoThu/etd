#include "otmpc/c_api.h"

#include <memory>
#include "otmpc/solver.hpp"
#include "otmpc/yaml_loader.hpp"

struct OtMpcHandle {
  std::unique_ptr<otmpc::TruckOTMPCSolver> solver;
};

namespace {

otmpc::SCDConfig FromCConfig(const OtMpcConfigC* cfg) {
  otmpc::SCDConfig scd;
  if (!cfg) return scd;
  if (cfg->n_particles > 0) scd.n_particles = cfg->n_particles;
  if (cfg->n_proposals > 0) scd.n_proposals = cfg->n_proposals;
  if (cfg->n_iterations > 0) scd.n_iterations = cfg->n_iterations;
  if (cfg->beta > 0.0f) scd.beta = cfg->beta;
  if (cfg->epsilon > 0.0f) scd.epsilon = cfg->epsilon;
  if (cfg->eta > 0.0f) scd.eta = cfg->eta;
  if (cfg->sigma > 0.0f) scd.sigma = cfg->sigma;
  if (cfg->global_ratio >= 0.0f) scd.global_ratio = cfg->global_ratio;
  if (cfg->global_sigma > 0.0f) scd.global_sigma = cfg->global_sigma;
  if (cfg->sinkhorn_iterations > 0) scd.sinkhorn_iterations = cfg->sinkhorn_iterations;
  scd.seed = cfg->seed;
  return scd;
}

}  // namespace

extern "C" {

OtMpcHandle* otmpc_create(const OtMpcConfigC* cfg) {
  const bool is_truck = (!cfg || cfg->is_truck != 0);
  otmpc::VehicleParams params = is_truck ? otmpc::VehicleParams::Robotruck49t()
                                         : otmpc::VehicleParams::NuPlanPassenger();
  auto* h = new OtMpcHandle();
  h->solver = std::make_unique<otmpc::TruckOTMPCSolver>(params, FromCConfig(cfg));
  return h;
}

OtMpcHandle* otmpc_create_from_yaml(const char* yaml_path, const OtMpcConfigC* cfg) {
  otmpc::VehicleParams params = otmpc::VehicleParams::Robotruck49t();
  if (yaml_path && yaml_path[0] != '\0') {
    if (!otmpc::LoadVehicleParamsFromYaml(yaml_path, &params)) {
      return nullptr;
    }
  }
  auto* h = new OtMpcHandle();
  h->solver = std::make_unique<otmpc::TruckOTMPCSolver>(params, FromCConfig(cfg));
  return h;
}

void otmpc_destroy(OtMpcHandle* handle) {
  delete handle;
}

int32_t otmpc_plan(
    OtMpcHandle* handle,
    const float* ego7,
    float cruise_speed,
    float lane_y_min,
    float lane_y_max,
    const float* obs7,
    int32_t num_obs,
    const float* e2e_pts4,
    const float* e2e_rel_times,
    int32_t num_e2e_modes,
    int32_t num_e2e_pts,
    const float* segs4,
    int32_t num_segs,
    float lane_half_width,
    const float* ext_sdf,
    int32_t sdf_nx,
    int32_t sdf_ny,
    float sdf_x_min,
    float sdf_y_min,
    float sdf_res,
    int32_t filter_self_obs,
    float* traj_out8,
    OtMpcPlanOutputC* meta_out) {
  if (!handle || !handle->solver || !ego7) return -1;

  otmpc::FrameInput frame;
  frame.ego = {ego7[0], ego7[1], ego7[2], ego7[3], ego7[4], ego7[5], ego7[6]};
  frame.cruise_speed = cruise_speed;
  frame.lane_y_min = lane_y_min;
  frame.lane_y_max = lane_y_max;
  frame.lane_half_width = (lane_half_width > 0.0f) ? lane_half_width : 3.25f;
  frame.filter_ego_self_obstacles = (filter_self_obs != 0);

  if (obs7 && num_obs > 0) {
    frame.obstacles.resize(num_obs);
    for (int i = 0; i < num_obs; ++i) {
      const float* o = obs7 + i * 7;
      frame.obstacles[i] = {o[0], o[1], o[2], o[3], o[4], o[5], o[6]};
    }
  }

  if (e2e_pts4 && e2e_rel_times && num_e2e_modes > 0 && num_e2e_pts > 0) {
    frame.e2e_priors.resize(num_e2e_modes);
    for (int m = 0; m < num_e2e_modes; ++m) {
      auto& pr = frame.e2e_priors[m];
      pr.points.resize(num_e2e_pts);
      pr.rel_times_s.assign(e2e_rel_times, e2e_rel_times + num_e2e_pts);
      for (int j = 0; j < num_e2e_pts; ++j) {
        const float* p = e2e_pts4 + (m * num_e2e_pts + j) * 4;
        pr.points[j] = {p[0], p[1], p[2], p[3]};
      }
    }
  }

  if (ext_sdf && sdf_nx > 0 && sdf_ny > 0) {
    frame.external_sdf = {ext_sdf, sdf_nx, sdf_ny, sdf_x_min, sdf_y_min, sdf_res};
  } else if (segs4 && num_segs > 0) {
    frame.centerline_segments.resize(num_segs);
    for (int s = 0; s < num_segs; ++s) {
      const float* sg = segs4 + s * 4;
      frame.centerline_segments[s] = {sg[0], sg[1], sg[2], sg[3]};
    }
  }

  const otmpc::PlanResult res = handle->solver->Plan(frame);

  if (traj_out8) {
    for (size_t i = 0; i < res.trajectory.size(); ++i) {
      const auto& pt = res.trajectory[i];
      float* dst = traj_out8 + i * 8;
      dst[0] = pt.t;
      dst[1] = pt.x;
      dst[2] = pt.y;
      dst[3] = pt.yaw;
      dst[4] = pt.v;
      dst[5] = pt.a;
      dst[6] = pt.kappa;
      dst[7] = pt.trailer_yaw;
    }
  }

  if (meta_out) {
    meta_out->horizon = static_cast<int32_t>(res.trajectory.size());
    meta_out->mrm_triggered = res.mrm_triggered ? 1 : 0;
    meta_out->filtered_self_obstacles = res.filtered_self_obstacles;
    meta_out->best_cost = res.best_cost;
    meta_out->elapsed_ms = res.elapsed_ms;
  }
  return 0;
}

}  // extern "C"

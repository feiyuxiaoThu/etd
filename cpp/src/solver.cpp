#include "otmpc/solver.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

#include "cuda_kernels.hpp"
#include "otmpc/priors_cpu.hpp"

namespace otmpc {

namespace {

void CheckCuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

cuda::DeviceTruckParams ToDeviceParams(const VehicleParams& p) {
  cuda::DeviceTruckParams d{};
  d.dt = p.dt;
  d.has_trailer = p.has_trailer ? 1 : 0;
  d.l1 = p.tractor_wheelbase;
  d.hitch_off = p.hitch_offset;
  d.l2 = p.trailer_wheelbase;
  auto tx = p.tractor_disc_x();
  for (int i = 0; i < 3; ++i) d.trc_x[i] = tx[i];
  d.trc_r = p.tractor_disc_radius();
  auto ts = p.trailer_disc_s();
  for (int i = 0; i < 5; ++i) d.trl_s[i] = ts[i];
  d.trl_r = p.trailer_disc_radius();
  d.v_min = p.v_min;
  d.v_max = p.v_max;
  d.a_min = p.a_min;
  d.a_max = p.a_max;
  d.steer_max = p.steer_max;
  d.alpha_a = std::min(1.0f, p.dt / std::max(p.tau_accel, 1e-4f));
  d.alpha_s = std::min(1.0f, p.dt / std::max(p.tau_steer, 1e-4f));
  d.max_hitch = p.max_hitch_angle;
  d.a_lat_max = p.a_lat_max;
  return d;
}

cuda::DeviceCostWeights ToDeviceWeights(const CostWeights& w) {
  cuda::DeviceCostWeights d{};
  d.safe_margin = w.safe_margin;
  d.w_coll = w.collision_weight;
  d.w_margin = w.margin_weight;
  d.w_road = w.road_weight;
  d.w_hitch = w.hitch_weight;
  d.w_lat = w.lat_accel_weight;
  d.w_speed = w.speed_weight;
  d.w_lane = w.lane_weight;
  d.w_yaw = w.yaw_weight;
  d.w_comfort = w.comfort_weight;
  d.w_prior = w.prior_weight;
  d.w_box = w.box_weight;
  return d;
}

}  // namespace

struct TruckOTMPCSolver::Impl {
  static constexpr int kDefaultSdfNx = 160;
  static constexpr int kDefaultSdfNy = 96;
  static constexpr int kMaxSegments = 512;

  cudaStream_t stream = nullptr;
  float* d_basis = nullptr;
  float* d_particles = nullptr;
  float* d_proposals = nullptr;
  float* d_priors = nullptr;
  float* d_costs = nullptr;
  uint8_t* d_safe = nullptr;
  ObstacleOBB* d_obs = nullptr;
  uint8_t* d_obs_has_pred = nullptr;
  PredictedPoint2D* d_obs_pred = nullptr;
  LineSegment2D* d_segs = nullptr;
  float* d_sdf = nullptr;
  size_t sdf_capacity = 0;

  cuda::DeviceTruckParams dev_params{};
  cuda::DeviceCostWeights dev_weights{};
  uint32_t frame_counter = 0;

  // Reusable host buffers (zero per-frame heap churn)
  std::vector<float> h_priors;
  std::vector<float> h_mrm;
  std::vector<float> h_particles;
  std::vector<float> h_p_costs;
  std::vector<uint8_t> h_p_safe;
  std::vector<float> h_controls;

  Impl(const VehicleParams& params, const SCDConfig& cfg,
       const CostWeights& weights, const BSplineBasis& basis) {
    dev_params = ToDeviceParams(params);
    dev_weights = ToDeviceWeights(weights);
    CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

    const int dim = 2 * cfg.n_knots;
    CheckCuda(cudaMalloc(&d_basis, basis.basis.size() * sizeof(float)), "malloc d_basis");
    CheckCuda(cudaMemcpyAsync(d_basis, basis.basis.data(),
                              basis.basis.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
              "memcpy d_basis");

    CheckCuda(cudaMalloc(&d_particles, cfg.n_particles * dim * sizeof(float)), "malloc d_particles");
    CheckCuda(cudaMalloc(&d_proposals, cfg.n_proposals * dim * sizeof(float)), "malloc d_proposals");
    CheckCuda(cudaMalloc(&d_priors, kMaxPriors * dim * sizeof(float)), "malloc d_priors");
    const int max_eval = std::max(cfg.n_proposals, cfg.n_particles);
    CheckCuda(cudaMalloc(&d_costs, max_eval * sizeof(float)), "malloc d_costs");
    CheckCuda(cudaMalloc(&d_safe, max_eval * sizeof(uint8_t)), "malloc d_safe");
    CheckCuda(cudaMalloc(&d_obs, kMaxObstacles * sizeof(ObstacleOBB)), "malloc d_obs");
    CheckCuda(cudaMalloc(&d_obs_has_pred, kMaxObstacles * sizeof(uint8_t)), "malloc d_obs_has_pred");
    CheckCuda(cudaMalloc(&d_obs_pred, kMaxObstacles * cfg.horizon * sizeof(PredictedPoint2D)),
              "malloc d_obs_pred");
    CheckCuda(cudaMalloc(&d_segs, kMaxSegments * sizeof(LineSegment2D)), "malloc d_segs");

    sdf_capacity = static_cast<size_t>(kDefaultSdfNx * kDefaultSdfNy);
    CheckCuda(cudaMalloc(&d_sdf, sdf_capacity * sizeof(float)), "malloc d_sdf");

    h_particles.resize(cfg.n_particles * dim);
    h_p_costs.resize(cfg.n_particles);
    h_p_safe.resize(cfg.n_particles);
    h_controls.resize(cfg.horizon * 2);
    CheckCuda(cudaStreamSynchronize(stream), "init sync");
  }

  ~Impl() {
    if (d_basis) cudaFree(d_basis);
    if (d_particles) cudaFree(d_particles);
    if (d_proposals) cudaFree(d_proposals);
    if (d_priors) cudaFree(d_priors);
    if (d_costs) cudaFree(d_costs);
    if (d_safe) cudaFree(d_safe);
    if (d_obs) cudaFree(d_obs);
    if (d_obs_has_pred) cudaFree(d_obs_has_pred);
    if (d_obs_pred) cudaFree(d_obs_pred);
    if (d_segs) cudaFree(d_segs);
    if (d_sdf) cudaFree(d_sdf);
    if (stream) cudaStreamDestroy(stream);
  }

  void EnsureSdfCapacity(size_t count) {
    if (count > sdf_capacity) {
      if (d_sdf) cudaFree(d_sdf);
      CheckCuda(cudaMalloc(&d_sdf, count * sizeof(float)), "realloc d_sdf");
      sdf_capacity = count;
    }
  }
};

TruckOTMPCSolver::TruckOTMPCSolver(const VehicleParams& params,
                                   const SCDConfig& cfg,
                                   const CostWeights& weights)
    : params_(params),
      cfg_(cfg),
      weights_(weights),
      basis_(BSplineBasis::Build(cfg.horizon, cfg.n_knots)),
      impl_(std::make_unique<Impl>(params_, cfg_, weights_, basis_)) {}

TruckOTMPCSolver::~TruckOTMPCSolver() = default;

void TruckOTMPCSolver::EvaluateKnotsGPU(const FrameInput& frame,
                                        const std::vector<float>& knots_flat,
                                        int num_knots_batch,
                                        const std::vector<float>& priors_flat,
                                        int num_priors,
                                        std::vector<float>& costs_out,
                                        std::vector<uint8_t>& safe_out) {
  const int dim = 2 * cfg_.n_knots;
  float* d_k = nullptr;
  float* d_c = nullptr;
  uint8_t* d_s = nullptr;
  CheckCuda(cudaMalloc(&d_k, num_knots_batch * dim * sizeof(float)), "eval d_k");
  CheckCuda(cudaMalloc(&d_c, num_knots_batch * sizeof(float)), "eval d_c");
  CheckCuda(cudaMalloc(&d_s, num_knots_batch * sizeof(uint8_t)), "eval d_s");
  CheckCuda(cudaMemcpyAsync(d_k, knots_flat.data(),
                            num_knots_batch * dim * sizeof(float),
                            cudaMemcpyHostToDevice, impl_->stream),
            "eval copy k");

  const int n_pr = std::min(num_priors, kMaxPriors);
  if (n_pr > 0) {
    CheckCuda(cudaMemcpyAsync(impl_->d_priors, priors_flat.data(),
                              n_pr * dim * sizeof(float),
                              cudaMemcpyHostToDevice, impl_->stream),
              "eval copy priors");
  }

  const int n_obs = std::min(static_cast<int>(frame.obstacles.size()), kMaxObstacles);
  if (n_obs > 0) {
    CheckCuda(cudaMemcpyAsync(impl_->d_obs, frame.obstacles.data(),
                              n_obs * sizeof(ObstacleOBB),
                              cudaMemcpyHostToDevice, impl_->stream),
              "eval copy obs");
  }

  int has_sdf = 0;
  int nx = Impl::kDefaultSdfNx;
  int ny = Impl::kDefaultSdfNy;
  float sdf_x_min = -24.0f, sdf_y_min = -24.0f, sdf_res = 0.5f;
  if (frame.external_sdf.data != nullptr && frame.external_sdf.nx > 0 &&
      frame.external_sdf.ny > 0) {
    has_sdf = 1;
    nx = frame.external_sdf.nx;
    ny = frame.external_sdf.ny;
    sdf_x_min = frame.external_sdf.x_min;
    sdf_y_min = frame.external_sdf.y_min;
    sdf_res = frame.external_sdf.res;
    impl_->EnsureSdfCapacity(static_cast<size_t>(nx * ny));
    CheckCuda(cudaMemcpyAsync(impl_->d_sdf, frame.external_sdf.data,
                              static_cast<size_t>(nx * ny) * sizeof(float),
                              cudaMemcpyHostToDevice, impl_->stream),
              "eval copy ext sdf");
  } else if (!frame.centerline_segments.empty()) {
    has_sdf = 1;
    const int n_seg = std::min(static_cast<int>(frame.centerline_segments.size()),
                               Impl::kMaxSegments);
    CheckCuda(cudaMemcpyAsync(impl_->d_segs, frame.centerline_segments.data(),
                              n_seg * sizeof(LineSegment2D),
                              cudaMemcpyHostToDevice, impl_->stream),
              "eval copy segs");
    cuda::LaunchCorridorSDF(impl_->d_segs, n_seg, impl_->d_sdf, nx, ny,
                            sdf_x_min, sdf_y_min, sdf_res,
                            frame.lane_half_width, impl_->stream);
  }

  cuda::LaunchRolloutEval(
      d_k, num_knots_batch, cfg_.n_knots, impl_->d_basis, cfg_.horizon,
      frame.ego, impl_->d_obs, n_obs, nullptr, nullptr,
      impl_->d_sdf, has_sdf, nx, ny,
      sdf_x_min, sdf_y_min, sdf_res, frame.cruise_speed,
      frame.lane_y_min, frame.lane_y_max, impl_->d_priors, n_pr,
      impl_->dev_params, impl_->dev_weights, d_c, d_s, impl_->stream);

  costs_out.resize(num_knots_batch);
  safe_out.resize(num_knots_batch);
  CheckCuda(cudaMemcpyAsync(costs_out.data(), d_c, num_knots_batch * sizeof(float),
                            cudaMemcpyDeviceToHost, impl_->stream),
            "eval copy costs");
  CheckCuda(cudaMemcpyAsync(safe_out.data(), d_s, num_knots_batch * sizeof(uint8_t),
                            cudaMemcpyDeviceToHost, impl_->stream),
            "eval copy safe");
  CheckCuda(cudaStreamSynchronize(impl_->stream), "eval sync");

  cudaFree(d_k);
  cudaFree(d_c);
  cudaFree(d_s);
}

PlanResult TruckOTMPCSolver::Plan(const FrameInput& frame) {
  const auto t0 = std::chrono::steady_clock::now();
  const int dim = 2 * cfg_.n_knots;

  // 1. CPU: Filter ego-trailer self-detections + build E2E & rule priors (<0.2 ms)
  std::vector<ObstacleOBB> obs = frame.obstacles;
  int filtered = 0;
  if (frame.filter_ego_self_obstacles && !obs.empty()) {
    filtered = FilterEgoSelfObstaclesCPU(frame.ego, params_, obs);
  }

  int num_priors = 0;
  BuildPriorsCPU(frame, params_, basis_, impl_->h_priors, num_priors, impl_->h_mrm);
  num_priors = std::min(num_priors, kMaxPriors);

  // Initialize N particles stratified across priors with small jitter
  std::mt19937 rng(cfg_.seed + impl_->frame_counter * 1013904223u);
  std::normal_distribution<float> nd(0.0f, 0.05f);
  for (int i = 0; i < cfg_.n_particles; ++i) {
    const int pi = i % std::max(num_priors, 1);
    for (int c = 0; c < dim; ++c) {
      const float base = (num_priors > 0) ? impl_->h_priors[pi * dim + c] : 0.0f;
      impl_->h_particles[i * dim + c] = std::max(-1.0f, std::min(1.0f, base + nd(rng)));
    }
  }

  // 2. Async upload priors, particles, obstacles, and road geometry to GPU
  CheckCuda(cudaMemcpyAsync(impl_->d_priors, impl_->h_priors.data(),
                            num_priors * dim * sizeof(float),
                            cudaMemcpyHostToDevice, impl_->stream),
            "copy priors");
  CheckCuda(cudaMemcpyAsync(impl_->d_particles, impl_->h_particles.data(),
                            cfg_.n_particles * dim * sizeof(float),
                            cudaMemcpyHostToDevice, impl_->stream),
            "copy particles");

  const int n_obs = std::min(static_cast<int>(obs.size()), kMaxObstacles);
  const uint8_t* d_has_pred_ptr = nullptr;
  const PredictedPoint2D* d_pred_ptr = nullptr;
  if (n_obs > 0) {
    CheckCuda(cudaMemcpyAsync(impl_->d_obs, obs.data(),
                              n_obs * sizeof(ObstacleOBB),
                              cudaMemcpyHostToDevice, impl_->stream),
              "copy obs");
    const bool has_pred_table =
        static_cast<int>(frame.obs_has_pred.size()) >= n_obs &&
        static_cast<int>(frame.obs_pred_trajs.size()) >= n_obs * cfg_.horizon;
    if (has_pred_table) {
      // Disable predictions for any obstacle that was filtered out as ego-self
      std::vector<uint8_t> mask(frame.obs_has_pred.begin(),
                                frame.obs_has_pred.begin() + n_obs);
      for (int k = 0; k < n_obs; ++k) {
        if (obs[k].x > 500.0f) mask[k] = 0;
      }
      CheckCuda(cudaMemcpyAsync(impl_->d_obs_has_pred, mask.data(),
                                n_obs * sizeof(uint8_t),
                                cudaMemcpyHostToDevice, impl_->stream),
                "copy obs_has_pred");
      CheckCuda(cudaMemcpyAsync(impl_->d_obs_pred, frame.obs_pred_trajs.data(),
                                n_obs * cfg_.horizon * sizeof(PredictedPoint2D),
                                cudaMemcpyHostToDevice, impl_->stream),
                "copy obs_pred");
      d_has_pred_ptr = impl_->d_obs_has_pred;
      d_pred_ptr = impl_->d_obs_pred;
    }
  }

  int has_sdf = 0;
  int nx = Impl::kDefaultSdfNx;
  int ny = Impl::kDefaultSdfNy;
  float sdf_x_min = -24.0f, sdf_y_min = -24.0f, sdf_res = 0.5f;
  if (frame.external_sdf.data != nullptr && frame.external_sdf.nx > 0 &&
      frame.external_sdf.ny > 0) {
    has_sdf = 1;
    nx = frame.external_sdf.nx;
    ny = frame.external_sdf.ny;
    sdf_x_min = frame.external_sdf.x_min;
    sdf_y_min = frame.external_sdf.y_min;
    sdf_res = frame.external_sdf.res;
    impl_->EnsureSdfCapacity(static_cast<size_t>(nx * ny));
    CheckCuda(cudaMemcpyAsync(impl_->d_sdf, frame.external_sdf.data,
                              static_cast<size_t>(nx * ny) * sizeof(float),
                              cudaMemcpyHostToDevice, impl_->stream),
              "copy ext sdf");
  } else if (!frame.centerline_segments.empty()) {
    has_sdf = 1;
    const int n_seg = std::min(static_cast<int>(frame.centerline_segments.size()),
                               Impl::kMaxSegments);
    CheckCuda(cudaMemcpyAsync(impl_->d_segs, frame.centerline_segments.data(),
                              n_seg * sizeof(LineSegment2D),
                              cudaMemcpyHostToDevice, impl_->stream),
              "copy segs");
    cuda::LaunchCorridorSDF(impl_->d_segs, n_seg, impl_->d_sdf, nx, ny,
                            sdf_x_min, sdf_y_min, sdf_res,
                            frame.lane_half_width, impl_->stream);
  }

  // 3. K rounds of fully GPU-resident Sinkhorn Coordinate Descent (zero CPU sync!)
  const int m_global = std::max(
      0, std::min(cfg_.n_proposals,
                  static_cast<int>(std::lround(cfg_.global_ratio * cfg_.n_proposals))));
  const uint32_t run_seed = cfg_.seed + impl_->frame_counter * 2654435761u;
  ++impl_->frame_counter;

  for (int it = 0; it < cfg_.n_iterations; ++it) {
    cuda::LaunchSampleProposals(
        impl_->d_particles, cfg_.n_particles, impl_->d_priors, num_priors,
        impl_->d_proposals, cfg_.n_proposals, m_global, dim,
        cfg_.sigma, cfg_.global_sigma, run_seed, it, impl_->stream);

    cuda::LaunchRolloutEval(
        impl_->d_proposals, cfg_.n_proposals, cfg_.n_knots, impl_->d_basis,
        cfg_.horizon, frame.ego, impl_->d_obs, n_obs,
        d_has_pred_ptr, d_pred_ptr, impl_->d_sdf, has_sdf,
        nx, ny, sdf_x_min, sdf_y_min, sdf_res, frame.cruise_speed,
        frame.lane_y_min, frame.lane_y_max, impl_->d_priors, num_priors,
        impl_->dev_params, impl_->dev_weights, impl_->d_costs, impl_->d_safe,
        impl_->stream);

    cuda::LaunchSinkhornUpdate(
        impl_->d_particles, cfg_.n_particles, impl_->d_proposals,
        cfg_.n_proposals, dim, impl_->d_costs, cfg_.beta, cfg_.epsilon,
        cfg_.eta, cfg_.sinkhorn_iterations, impl_->stream);
  }

  // 4. Final safety gate on N particles (1 tiny kernel + 1 single stream sync)
  cuda::LaunchRolloutEval(
      impl_->d_particles, cfg_.n_particles, cfg_.n_knots, impl_->d_basis,
      cfg_.horizon, frame.ego, impl_->d_obs, n_obs,
      d_has_pred_ptr, d_pred_ptr, impl_->d_sdf, has_sdf,
      nx, ny, sdf_x_min, sdf_y_min, sdf_res, frame.cruise_speed,
      frame.lane_y_min, frame.lane_y_max, impl_->d_priors, num_priors,
      impl_->dev_params, impl_->dev_weights, impl_->d_costs, impl_->d_safe,
      impl_->stream);

  CheckCuda(cudaMemcpyAsync(impl_->h_particles.data(), impl_->d_particles,
                            cfg_.n_particles * dim * sizeof(float),
                            cudaMemcpyDeviceToHost, impl_->stream),
            "copy particles back");
  CheckCuda(cudaMemcpyAsync(impl_->h_p_costs.data(), impl_->d_costs,
                            cfg_.n_particles * sizeof(float),
                            cudaMemcpyDeviceToHost, impl_->stream),
            "copy costs back");
  CheckCuda(cudaMemcpyAsync(impl_->h_p_safe.data(), impl_->d_safe,
                            cfg_.n_particles * sizeof(uint8_t),
                            cudaMemcpyDeviceToHost, impl_->stream),
            "copy safe back");
  CheckCuda(cudaStreamSynchronize(impl_->stream), "plan sync");

  // 5. Select lowest-cost safe particle, else deterministic MRM brake fallback
  int best_i = -1;
  float best_cost = 1e30f;
  for (int i = 0; i < cfg_.n_particles; ++i) {
    if (impl_->h_p_safe[i] && impl_->h_p_costs[i] < best_cost) {
      best_cost = impl_->h_p_costs[i];
      best_i = i;
    }
  }

  PlanResult res;
  res.filtered_self_obstacles = filtered;
  if (best_i >= 0) {
    res.mrm_triggered = false;
    res.best_cost = best_cost;
    res.best_knots.assign(impl_->h_particles.begin() + best_i * dim,
                          impl_->h_particles.begin() + (best_i + 1) * dim);
  } else {
    res.mrm_triggered = true;
    res.best_cost = best_cost;
    res.best_knots = impl_->h_mrm;
  }

  basis_.Decode(res.best_knots.data(), impl_->h_controls.data());
  res.trajectory = RolloutTrajectoryCPU(
      frame.ego, impl_->h_controls.data(), cfg_.horizon, params_);

  // Lightweight CPU diagnostics on the selected 1 trajectory (<0.05 ms)
  const auto trc_x = params_.tractor_disc_x();
  const auto trl_s = params_.trailer_disc_s();
  const float trc_r = params_.tractor_disc_radius();
  const float trl_r = params_.trailer_disc_radius();
  const int n_discs = params_.has_trailer ? 8 : 3;
  const bool use_pred_tbl =
      static_cast<int>(frame.obs_has_pred.size()) >= n_obs &&
      static_cast<int>(frame.obs_pred_trajs.size()) >= n_obs * cfg_.horizon;

  float prev_x = frame.ego.px;
  float prev_y = frame.ego.py;
  float prev_k = std::tan(frame.ego.steer) / params_.tractor_wheelbase;
  float cum_len = 0.0f;
  for (int t = 0; t < static_cast<int>(res.trajectory.size()); ++t) {
    const auto& pt = res.trajectory[t];
    cum_len += std::hypot(pt.x - prev_x, pt.y - prev_y);
    prev_x = pt.x;
    prev_y = pt.y;
    res.max_delta_kappa = std::max(res.max_delta_kappa, std::abs(pt.kappa - prev_k));
    prev_k = pt.kappa;
    res.max_lat_accel_mps2 = std::max(res.max_lat_accel_mps2, pt.v * pt.v * std::abs(pt.kappa));
    if (params_.has_trailer) {
      const float hdeg = std::abs(wrap_angle(pt.yaw - pt.trailer_yaw)) * 57.2957795f;
      res.max_hitch_deg = std::max(res.max_hitch_deg, hdeg);
    }

    if (n_obs == 0) continue;
    const float c1 = std::cos(pt.yaw), s1 = std::sin(pt.yaw);
    const float c2 = std::cos(pt.trailer_yaw), s2 = std::sin(pt.trailer_yaw);
    const float hx = pt.x - params_.hitch_offset * c1;
    const float hy = pt.y - params_.hitch_offset * s1;
    for (int d_i = 0; d_i < n_discs; ++d_i) {
      const float dx_c = (d_i < 3) ? (pt.x + trc_x[d_i] * c1) : (hx - trl_s[d_i - 3] * c2);
      const float dy_c = (d_i < 3) ? (pt.y + trc_x[d_i] * s1) : (hy - trl_s[d_i - 3] * s2);
      const float dr = (d_i < 3) ? trc_r : trl_r;
      for (int k = 0; k < n_obs; ++k) {
        if (obs[k].x > 500.0f) continue;
        float ox, oy, oth;
        if (use_pred_tbl && frame.obs_has_pred[k]) {
          const auto& pp = frame.obs_pred_trajs[k * cfg_.horizon + t];
          ox = pp.x;
          oy = pp.y;
          oth = pp.yaw;
        } else {
          ox = obs[k].x + pt.t * obs[k].vx;
          oy = obs[k].y + pt.t * obs[k].vy;
          oth = obs[k].yaw;
        }
        const float co = std::cos(oth), so = std::sin(oth);
        const float rx = dx_c - ox, ry = dy_c - oy;
        const float lx = rx * co + ry * so;
        const float ly = -rx * so + ry * co;
        const float qx = std::abs(lx) - 0.5f * obs[k].length;
        const float qy = std::abs(ly) - 0.5f * obs[k].width;
        const float gap =
            (std::hypot(std::max(qx, 0.0f), std::max(qy, 0.0f)) +
             std::min(std::max(qx, qy), 0.0f)) -
            dr;
        if (d_i < 3) {
          res.min_tractor_gap_m = std::min(res.min_tractor_gap_m, gap);
        } else {
          res.min_trailer_gap_m = std::min(res.min_trailer_gap_m, gap);
        }
      }
    }
  }
  res.path_length_m = cum_len;

  const auto t1 = std::chrono::steady_clock::now();
  res.elapsed_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
  return res;
}

}  // namespace otmpc

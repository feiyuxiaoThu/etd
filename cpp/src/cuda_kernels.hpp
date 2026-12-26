#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "otmpc/types.hpp"

namespace otmpc {
namespace cuda {

// Device-friendly POD structs for zero-overhead kernel arguments.
struct DeviceTruckParams {
  float dt;
  int has_trailer;
  float l1;
  float hitch_off;
  float l2;
  float trc_x[3];
  float trc_r;
  float trl_s[5];
  float trl_r;
  float v_min, v_max, a_min, a_max, steer_max;
  float alpha_a, alpha_s;
  float max_hitch, a_lat_max;
};

struct DeviceCostWeights {
  float safe_margin;
  float w_coll, w_margin, w_road, w_hitch, w_lat;
  float w_speed, w_lane, w_yaw, w_comfort, w_prior, w_box;
};

void LaunchCorridorSDF(const LineSegment2D* d_segs, int num_segs,
                       float* d_sdf, int nx, int ny,
                       float x_min, float y_min, float res,
                       float lane_half_width, cudaStream_t stream);

void LaunchSampleProposals(const float* d_particles, int n_particles,
                           const float* d_priors, int n_priors,
                           float* d_proposals, int n_proposals, int m_global,
                           int dim, float sigma, float global_sigma,
                           uint32_t seed, int iter_idx, cudaStream_t stream);

void LaunchRolloutEval(const float* d_knots, int m, int n_knots,
                       const float* d_basis, int horizon,
                       const EgoState7D& start,
                       const ObstacleOBB* d_obs, int num_obs,
                       const uint8_t* d_obs_has_pred,
                       const PredictedPoint2D* d_obs_pred,
                       const float* d_sdf, int has_sdf, int nx, int ny,
                       float sdf_x_min, float sdf_y_min, float sdf_res,
                       float cruise_speed, float lane_y_min, float lane_y_max,
                       const float* d_priors, int num_priors,
                       const DeviceTruckParams& params,
                       const DeviceCostWeights& weights,
                       float* d_costs, uint8_t* d_safe,
                       cudaStream_t stream);

// Single-block shared-memory fused 30-step log-domain Sinkhorn + barycentric update!
void LaunchSinkhornUpdate(float* d_particles, int n_particles,
                          const float* d_proposals, int n_proposals, int dim,
                          const float* d_costs, float beta, float epsilon,
                          float eta, int sinkhorn_iters, cudaStream_t stream);

}  // namespace cuda
}  // namespace otmpc

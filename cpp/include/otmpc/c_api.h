#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OtMpcHandle OtMpcHandle;

typedef struct OtMpcConfigC {
  int32_t is_truck;             // 1 = Robotruck49t (8 discs), 0 = NuPlanPassenger (3 discs)
  int32_t n_particles;          // default 12
  int32_t n_proposals;          // default 128 or 512
  int32_t n_iterations;         // default 4
  float beta;                   // default 0.15
  float epsilon;                // default 0.05
  float eta;                    // default 0.5
  float sigma;                  // default 0.25
  float global_ratio;           // default 0.2
  float global_sigma;           // default 0.45
  int32_t sinkhorn_iterations;  // default 30
  uint32_t seed;
} OtMpcConfigC;

typedef struct OtMpcPlanOutputC {
  int32_t horizon;
  int32_t mrm_triggered;
  int32_t filtered_self_obstacles;
  float best_cost;
  float elapsed_ms;
} OtMpcPlanOutputC;

OtMpcHandle* otmpc_create(const OtMpcConfigC* cfg);
OtMpcHandle* otmpc_create_from_yaml(const char* yaml_path, const OtMpcConfigC* cfg);
void otmpc_destroy(OtMpcHandle* handle);

// Run one planning cycle.
// - ego7: float[7] = {px, py, yaw1, v, a, steer, yaw2}
// - obs7: float[num_obs * 7] = {x, y, vx, vy, yaw, length, width}
// - e2e_pts4: float[num_e2e_modes * num_e2e_pts * 4] = {x, y, theta, v} (nullable)
// - e2e_rel_times: float[num_e2e_pts] (nullable)
// - segs4: float[num_segs * 4] = {x0, y0, x1, y1} curved centerlines (nullable)
// - ext_sdf: float[sdf_nx * sdf_ny] precomputed Map SDF (nullable, overrides segs4)
// - traj_out8: float[horizon * 8] = {t, x, y, yaw, v, a, kappa, trailer_yaw}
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
    OtMpcPlanOutputC* meta_out);

#ifdef __cplusplus
}
#endif

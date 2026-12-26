#include "cuda_kernels.hpp"

#include <cmath>

namespace otmpc {
namespace cuda {

namespace {

__device__ __forceinline__ float WrapAngleDev(float a) {
  constexpr float kPi = 3.14159265358979323846f;
  constexpr float kTwoPi = 6.28318530717958647692f;
  return a - kTwoPi * floorf((a + kPi) / kTwoPi);
}

__global__ void RolloutEvalKernel(
    const float* __restrict__ knots, int m, int n_knots,
    const float* __restrict__ basis, int horizon,
    EgoState7D start,
    const ObstacleOBB* __restrict__ obs, int num_obs,
    const uint8_t* __restrict__ obs_has_pred,
    const PredictedPoint2D* __restrict__ obs_pred,
    const float* __restrict__ sdf, int has_sdf, int nx, int ny,
    float sdf_x_min, float sdf_y_min, float sdf_res,
    float cruise_speed, float lane_y_min, float lane_y_max,
    const float* __restrict__ priors, int num_priors,
    DeviceTruckParams p, DeviceCostWeights w,
    float* __restrict__ costs_out, uint8_t* __restrict__ safe_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= m) return;

  const int dim = 2 * n_knots;
  const float* my_knots = knots + idx * dim;

  // Load candidate knots into registers (max 16 knots = 32 floats)
  float k_reg[32];
  float box_cost = 0.0f;
  for (int i = 0; i < dim; ++i) {
    const float kv = my_knots[i];
    k_reg[i] = kv;
    const float ex = fmaxf(fabsf(kv) - 1.0f, 0.0f);
    box_cost += ex * ex;
  }
  box_cost *= w.w_box;

  // Lightweight E2E prior anchor cost
  float prior_cost = 0.0f;
  if (num_priors > 0 && priors != nullptr) {
    float min_d2 = 1e12f;
    for (int pi = 0; pi < num_priors; ++pi) {
      const float* pr = priors + pi * dim;
      float d2 = 0.0f;
      for (int i = 0; i < dim; ++i) {
        const float df = k_reg[i] - pr[i];
        d2 += df * df;
      }
      min_d2 = fminf(min_d2, d2);
    }
    prior_cost = min_d2 * w.w_prior;
  }

  float px = start.px;
  float py = start.py;
  float yaw1 = start.yaw1;
  float v = start.v;
  float a = start.a;
  float steer = start.steer;
  float yaw2 = start.yaw2;
  float prev_a = a;
  float prev_steer = steer;

  float total_cost = box_cost + prior_cost;
  float min_obs_gap = 1e6f;
  float min_road_margin = 1e6f;
  float max_hitch_seen = 0.0f;

  const float inv_l2 = 1.0f / p.l2;
  const float h_ratio = p.hitch_off * inv_l2;
  const float inv_dt = 1.0f / p.dt;
  const int n_discs = p.has_trailer ? 8 : 3;

  for (int t = 0; t < horizon; ++t) {
    // Decode B-spline controls for step t on-the-fly in registers
    float u0 = 0.0f;
    float u1 = 0.0f;
    const float* b_row = basis + t * n_knots;
    for (int k = 0; k < n_knots; ++k) {
      const float bv = b_row[k];
      u0 += bv * k_reg[2 * k];
      u1 += bv * k_reg[2 * k + 1];
    }
    u0 = fminf(fmaxf(u0, -1.0f), 1.0f);
    u1 = fminf(fmaxf(u1, -1.0f), 1.0f);

    const float a_cmd = (u0 >= 0.0f) ? (u0 * p.a_max) : (u0 * (-p.a_min));
    const float steer_cmd = u1 * p.steer_max;

    const float a_next = fminf(fmaxf(a + p.alpha_a * (a_cmd - a), p.a_min), p.a_max);
    const float steer_next = fminf(
        fmaxf(steer + p.alpha_s * (steer_cmd - steer), -p.steer_max), p.steer_max);
    const float v_next = fminf(fmaxf(v + p.dt * a_next, p.v_min), p.v_max);
    const float v_mid = 0.5f * (v + v_next);
    const float tan_s = tanf(steer_next);
    const float yaw_mid = yaw1 + 0.5f * p.dt * v_mid / p.l1 * tan_s;

    px += p.dt * v_mid * cosf(yaw_mid);
    py += p.dt * v_mid * sinf(yaw_mid);
    const float yaw1_next = WrapAngleDev(yaw1 + p.dt * v_next / p.l1 * tan_s);

    if (p.has_trailer) {
      const float dth1 = WrapAngleDev(yaw1_next - yaw1);
      const float w1 = dth1 * inv_dt;

      const float h1 = yaw1 - yaw2;
      const float k1 = (v_mid * inv_l2) * sinf(h1) - h_ratio * w1 * cosf(h1);
      const float h2 = (yaw1 + 0.5f * dth1) - (yaw2 + 0.5f * p.dt * k1);
      const float k2 = (v_mid * inv_l2) * sinf(h2) - h_ratio * w1 * cosf(h2);
      const float h3 = (yaw1 + 0.5f * dth1) - (yaw2 + 0.5f * p.dt * k2);
      const float k3 = (v_mid * inv_l2) * sinf(h3) - h_ratio * w1 * cosf(h3);
      const float h4 = (yaw1 + dth1) - (yaw2 + p.dt * k3);
      const float k4 = (v_mid * inv_l2) * sinf(h4) - h_ratio * w1 * cosf(h4);
      yaw2 = WrapAngleDev(yaw2 + (p.dt / 6.0f) * (k1 + 2.0f * k2 + 2.0f * k3 + k4));
    } else {
      yaw2 = yaw1_next;
    }

    yaw1 = yaw1_next;
    v = v_next;
    a = a_next;
    steer = steer_next;

    // Hitch, lateral accel, speed, lane, yaw, comfort costs
    if (p.has_trailer) {
      const float hitch_abs = fabsf(WrapAngleDev(yaw1 - yaw2));
      max_hitch_seen = fmaxf(max_hitch_seen, hitch_abs);
      const float h_ex = fmaxf(hitch_abs - p.max_hitch, 0.0f);
      total_cost += ((h_ex > 0.0f ? 1.0f : 0.0f) + h_ex * h_ex) * w.w_hitch;
    }

    const float a_lat = fabsf((v * v) / p.l1 * tan_s);
    const float lat_ex = fmaxf(a_lat - p.a_lat_max, 0.0f);
    total_cost += (lat_ex * lat_ex) * w.w_lat;

    const float dv = v - cruise_speed;
    total_cost += dv * dv * w.w_speed;
    total_cost += py * py * w.w_lane;
    total_cost += (yaw1 * yaw1 + 0.5f * yaw2 * yaw2) * w.w_yaw;
    total_cost += (u0 * u0 + u1 * u1) * (0.1f * w.w_comfort);
    if (t > 0) {
      const float jerk = (a - prev_a) * inv_dt;
      const float s_rate = (steer - prev_steer) * inv_dt;
      total_cost += (0.25f * jerk * jerk + 4.0f * s_rate * s_rate) * w.w_comfort;
    }
    prev_a = a;
    prev_steer = steer;

    // 8-disc (or 3-disc for passenger) footprint checks
    const float c1 = cosf(yaw1);
    const float s1 = sinf(yaw1);
    const float c2 = cosf(yaw2);
    const float s2 = sinf(yaw2);
    const float hx = px - p.hitch_off * c1;
    const float hy = py - p.hitch_off * s1;
    const float t_sec = static_cast<float>(t + 1) * p.dt;

    for (int d_i = 0; d_i < n_discs; ++d_i) {
      float dx_c, dy_c, dr;
      if (d_i < 3) {
        dx_c = px + p.trc_x[d_i] * c1;
        dy_c = py + p.trc_x[d_i] * s1;
        dr = p.trc_r;
      } else {
        const float ds = p.trl_s[d_i - 3];
        dx_c = hx - ds * c2;
        dy_c = hy - ds * s2;
        dr = p.trl_r;
      }

      // Road corridor boundary (2D Map SDF or straight corridor)
      float r_margin, r_viol;
      if (has_sdf) {
        const float gx = fminf(fmaxf((dx_c - sdf_x_min) / sdf_res, 0.0f),
                               static_cast<float>(nx) - 1.001f);
        const float gy = fminf(fmaxf((dy_c - sdf_y_min) / sdf_res, 0.0f),
                               static_cast<float>(ny) - 1.001f);
        const int ix0 = static_cast<int>(gx);
        const int iy0 = static_cast<int>(gy);
        const int ix1 = min(ix0 + 1, nx - 1);
        const int iy1 = min(iy0 + 1, ny - 1);
        const float fx = gx - static_cast<float>(ix0);
        const float fy = gy - static_cast<float>(iy0);
        const float v00 = sdf[ix0 * ny + iy0];
        const float v10 = sdf[ix1 * ny + iy0];
        const float v01 = sdf[ix0 * ny + iy1];
        const float v11 = sdf[ix1 * ny + iy1];
        const float sdf_v = (1.0f - fx) * (1.0f - fy) * v00 +
                            fx * (1.0f - fy) * v10 +
                            (1.0f - fx) * fy * v01 + fx * fy * v11;
        r_margin = sdf_v - dr;
        r_viol = fmaxf(-r_margin, 0.0f);
      } else {
        const float m_lo = dy_c - dr - lane_y_min;
        const float m_hi = lane_y_max - (dy_c + dr);
        r_margin = fminf(m_lo, m_hi);
        r_viol = fmaxf(-m_lo, 0.0f) + fmaxf(-m_hi, 0.0f);
      }
      min_road_margin = fminf(min_road_margin, r_margin);
      total_cost += ((r_viol > 0.0f ? 1.0f : 0.0f) + r_viol * r_viol) * w.w_road;

      // Exact 2D OBB SDF against dynamic obstacles (neural prediction table or CV fallback)
      for (int k = 0; k < num_obs; ++k) {
        const ObstacleOBB o = obs[k];
        float ox, oy, oth;
        if (obs_has_pred != nullptr && obs_has_pred[k]) {
          const PredictedPoint2D pt = obs_pred[k * horizon + t];
          ox = pt.x;
          oy = pt.y;
          oth = pt.yaw;
        } else {
          ox = o.x + t_sec * o.vx;
          oy = o.y + t_sec * o.vy;
          oth = o.yaw;
        }
        const float co = cosf(oth);
        const float so = sinf(oth);
        const float rx = dx_c - ox;
        const float ry = dy_c - oy;
        const float lx = rx * co + ry * so;
        const float ly = -rx * so + ry * co;
        const float qx = fabsf(lx) - 0.5f * o.length;
        const float qy = fabsf(ly) - 0.5f * o.width;
        const float qxp = fmaxf(qx, 0.0f);
        const float qyp = fmaxf(qy, 0.0f);
        const float outside = sqrtf(qxp * qxp + qyp * qyp);
        const float inside = fminf(fmaxf(qx, qy), 0.0f);
        const float gap = (outside + inside) - dr;
        min_obs_gap = fminf(min_obs_gap, gap);
        const float pen = fmaxf(-gap, 0.0f);
        const float intr = fmaxf(w.safe_margin - gap, 0.0f);
        total_cost += ((pen > 0.0f ? 1.0f : 0.0f) + pen * pen) * w.w_coll;
        total_cost += (intr * intr) * w.w_margin;
      }
    }
  }

  costs_out[idx] = total_cost;
  const bool ok = (min_obs_gap >= 0.0f) && (min_road_margin >= 0.0f) &&
                  (!p.has_trailer || max_hitch_seen <= p.max_hitch);
  safe_out[idx] = ok ? 1 : 0;
}

}  // namespace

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
                       cudaStream_t stream) {
  const int block = 128;
  const int grid = (m + block - 1) / block;
  RolloutEvalKernel<<<grid, block, 0, stream>>>(
      d_knots, m, n_knots, d_basis, horizon, start, d_obs, num_obs,
      d_obs_has_pred, d_obs_pred,
      d_sdf, has_sdf, nx, ny, sdf_x_min, sdf_y_min, sdf_res,
      cruise_speed, lane_y_min, lane_y_max, d_priors, num_priors,
      params, weights, d_costs, d_safe);
}

}  // namespace cuda
}  // namespace otmpc

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace otmpc {

constexpr int kHorizonDefault = 40;
constexpr int kKnotsDefault = 8;
constexpr int kMaxObstacles = 32;
constexpr int kMaxPriors = 16;
constexpr int kNumDiscs = 8;

inline float wrap_angle(float a) {
  constexpr float kPi = 3.14159265358979323846f;
  constexpr float kTwoPi = 6.28318530717958647692f;
  return a - kTwoPi * std::floor((a + kPi) / kTwoPi);
}

struct VehicleParams {
  float dt = 0.1f;
  bool has_trailer = true;

  // Tractor / single-vehicle geometry (default: HR robotruck vehicle_param.yaml)
  float tractor_wheelbase = 4.475f;
  float tractor_length = 7.5f;
  float tractor_width = 3.056f;
  float tractor_rear_overhang = 1.504f;

  // Articulated semi-trailer geometry (ignored when has_trailer == false)
  float hitch_offset = -0.326f;  // negative = ahead of rear axle
  float trailer_length = 13.0f;
  float trailer_width = 2.55f;
  float trailer_wheelbase = 8.095f;
  float trailer_rear_overhang = 3.55f;

  // Dynamics & actuator limits
  float v_min = 0.0f;
  float v_max = 15.0f;
  float a_min = -4.0f;
  float a_max = 1.5f;
  float steer_max = 0.712f;
  float tau_accel = 0.35f;
  float tau_steer = 0.27f;
  float max_hitch_angle = 65.0f * 3.14159265358979323846f / 180.0f;
  float a_lat_max = 2.5f;

  float tractor_disc_radius() const { return 0.5f * tractor_width; }
  float trailer_disc_radius() const { return 0.5f * trailer_width; }

  std::array<float, 3> tractor_disc_x() const {
    const float r = tractor_disc_radius();
    const float rear = -tractor_rear_overhang + r;
    const float front = (tractor_length - tractor_rear_overhang) - r;
    return {rear, 0.5f * (rear + front), front};
  }

  std::array<float, 5> trailer_disc_s() const {
    const float r = trailer_disc_radius();
    const float tail = trailer_wheelbase + trailer_rear_overhang;
    const float front = tail - trailer_length;
    const float s_front = front + r;
    const float s_tail = tail - r;
    std::array<float, 5> out{};
    for (int i = 0; i < 5; ++i) {
      out[i] = s_front + (s_tail - s_front) * (static_cast<float>(i) / 4.0f);
    }
    return out;
  }

  static VehicleParams Robotruck49t() { return VehicleParams{}; }

  static VehicleParams NuPlanPassenger() {
    VehicleParams p;
    p.has_trailer = false;
    p.tractor_wheelbase = 3.089f;
    p.tractor_length = 5.176f;
    p.tractor_width = 2.297f;
    p.tractor_rear_overhang = 1.127f;
    p.v_max = 20.0f;
    p.a_min = -4.5f;
    p.a_max = 3.0f;
    p.steer_max = 0.55f;
    p.tau_accel = 0.20f;
    p.tau_steer = 0.15f;
    p.a_lat_max = 3.5f;
    return p;
  }
};

struct SCDConfig {
  int n_particles = 12;
  int n_proposals = 128;
  int n_iterations = 4;
  float beta = 0.15f;
  float epsilon = 0.05f;
  float eta = 0.5f;
  float sigma = 0.25f;
  float global_ratio = 0.2f;
  float global_sigma = 0.45f;
  int sinkhorn_iterations = 30;
  int horizon = kHorizonDefault;
  int n_knots = kKnotsDefault;
  uint32_t seed = 0;
};

struct CostWeights {
  float safe_margin = 0.5f;
  float collision_weight = 8000.0f;
  float margin_weight = 250.0f;
  float road_weight = 4000.0f;
  float hitch_weight = 3000.0f;
  float lat_accel_weight = 120.0f;
  float lane_weight = 0.6f;
  float speed_weight = 0.8f;
  float yaw_weight = 15.0f;
  float comfort_weight = 2.0f;
  float prior_weight = 1.0f;
  float box_weight = 200.0f;
};

struct EgoState7D {
  float px = 0.0f;
  float py = 0.0f;
  float yaw1 = 0.0f;
  float v = 0.0f;
  float a = 0.0f;
  float steer = 0.0f;
  float yaw2 = 0.0f;
};

struct ObstacleOBB {
  float x = 1e4f;
  float y = 1e4f;
  float vx = 0.0f;
  float vy = 0.0f;
  float yaw = 0.0f;
  float length = 0.3f;
  float width = 0.3f;
};

struct PredictedPoint2D {
  float x = 1e4f;
  float y = 1e4f;
  float yaw = 0.0f;
};

struct Waypoint {
  float x = 0.0f;
  float y = 0.0f;
  float theta = 0.0f;
  float v = 0.0f;
};

struct E2EPriorTrajectory {
  std::vector<Waypoint> points;
  std::vector<float> rel_times_s;
};

struct LineSegment2D {
  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
};

struct MapSDFView {
  const float* data = nullptr;  // Row-major (nx, ny)
  int nx = 0;
  int ny = 0;
  float x_min = -24.0f;
  float y_min = -24.0f;
  float res = 0.5f;
};

struct FrameInput {
  EgoState7D ego{};
  float cruise_speed = 0.0f;
  float lane_y_min = -5.625f;
  float lane_y_max = 5.625f;
  std::vector<ObstacleOBB> obstacles;
  // Optional per-obstacle predicted trajectories in base_link:
  // obs_has_pred[k] == 1 -> use obs_pred_trajs[k * horizon + t], else CV fallback.
  std::vector<uint8_t> obs_has_pred;
  std::vector<PredictedPoint2D> obs_pred_trajs;
  std::vector<E2EPriorTrajectory> e2e_priors;

  // Road geometry: either provide an external precomputed MapSDF (e.g. nuPlan HD Map)
  // OR provide curved centerline segments (e.g. HR corrected_route_line) built on GPU.
  MapSDFView external_sdf{};
  std::vector<LineSegment2D> centerline_segments;
  float lane_half_width = 3.25f;

  bool filter_ego_self_obstacles = true;
  bool include_rule_priors = true;
};

struct TrajectoryPoint {
  float t = 0.0f;
  float x = 0.0f;
  float y = 0.0f;
  float yaw = 0.0f;
  float v = 0.0f;
  float a = 0.0f;
  float kappa = 0.0f;
  float trailer_yaw = 0.0f;
};

struct PlanResult {
  std::vector<TrajectoryPoint> trajectory;
  std::vector<float> best_knots;  // length 2 * n_knots
  float best_cost = 0.0f;
  bool mrm_triggered = false;
  int filtered_self_obstacles = 0;
  float elapsed_ms = 0.0f;

  // Per-frame safety & comfort diagnostics (computed over chosen trajectory)
  float min_tractor_gap_m = 1e4f;
  float min_trailer_gap_m = 1e4f;
  float max_hitch_deg = 0.0f;
  float max_lat_accel_mps2 = 0.0f;
  float max_delta_kappa = 0.0f;
  float path_length_m = 0.0f;
};

}  // namespace otmpc

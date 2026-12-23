#include "otmpc/hitch_observer.hpp"

#include <algorithm>
#include <cmath>

namespace otmpc {

namespace {
constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
}

float TrailerHitchObserver::StepTrailerRK4(float yaw1_start, float yaw1_end,
                                           float yaw2, float v_avg, float dt,
                                           float trailer_wheelbase,
                                           float hitch_offset) {
  if (dt <= 1e-6f) return wrap_angle(yaw2);
  const float dth1 = wrap_angle(yaw1_end - yaw1_start);
  const float w1 = dth1 / dt;
  const float inv_l2 = 1.0f / trailer_wheelbase;
  const float h_ratio = hitch_offset * inv_l2;

  auto deriv = [&](float tau, float th2) {
    const float h = (yaw1_start + tau * dth1) - th2;
    return (v_avg * inv_l2) * std::sin(h) - h_ratio * w1 * std::cos(h);
  };

  const float k1 = deriv(0.0f, yaw2);
  const float k2 = deriv(0.5f, yaw2 + 0.5f * dt * k1);
  const float k3 = deriv(0.5f, yaw2 + 0.5f * dt * k2);
  const float k4 = deriv(1.0f, yaw2 + dt * k3);
  return wrap_angle(yaw2 + (dt / 6.0f) * (k1 + 2.0f * k2 + 2.0f * k3 + k4));
}

void TrailerHitchObserver::Reset(float yaw1_rad, float lidar_angle_deg,
                                 int lidar_flag) {
  yaw2_rad_ = yaw1_rad;
  if (lidar_flag != 0 && std::abs(lidar_angle_deg) < cfg_.max_valid_deg) {
    yaw2_rad_ = wrap_angle(yaw1_rad - cfg_.lidar_sign * (lidar_angle_deg * kDegToRad));
  }
  hitch_rad_ = wrap_angle(yaw1_rad - yaw2_rad_);
  last_yaw1_ = yaw1_rad;
  last_v_ = 0.0f;
  consist_buf_.clear();
  initialized_ = true;
}

float TrailerHitchObserver::Update(double timestamp_s, float yaw1_rad,
                                   float speed_mps, float lidar_angle_deg,
                                   int lidar_flag) {
  if (!initialized_) {
    Reset(yaw1_rad, lidar_angle_deg, lidar_flag);
    last_t_ = timestamp_s;
    last_v_ = speed_mps;
    return hitch_rad_;
  }

  const float dt = static_cast<float>(timestamp_s - last_t_);
  const float dth1 = wrap_angle(yaw1_rad - last_yaw1_);
  // Guard against localization re-init / yaw-source switch / large time gaps
  if (dt <= 0.0f || dt > 0.5f || std::abs(dth1) > 0.35f) {
    yaw2_rad_ = wrap_angle(yaw1_rad - hitch_rad_);
    last_t_ = timestamp_s;
    last_yaw1_ = yaw1_rad;
    last_v_ = speed_mps;
    consist_buf_.clear();
    return hitch_rad_;
  }
  const float v_avg = 0.5f * (last_v_ + speed_mps);
  const float yaw2_pred = StepTrailerRK4(
      last_yaw1_, yaw1_rad, yaw2_rad_, v_avg, std::max(dt, 1e-3f),
      cfg_.trailer_wheelbase, cfg_.hitch_offset);
  const float h_pred = wrap_angle(yaw1_rad - yaw2_pred);

  if (lidar_flag != 0 && std::abs(lidar_angle_deg) < cfg_.max_valid_deg) {
    const float z = cfg_.lidar_sign * (lidar_angle_deg * kDegToRad);
    consist_buf_.push_back(z);
    if (consist_buf_.size() > 5) consist_buf_.pop_front();

    const float innov = wrap_angle(z - h_pred);
    bool stable = false;
    if (consist_buf_.size() == 5) {
      auto mm = std::minmax_element(consist_buf_.begin(), consist_buf_.end());
      stable = (*mm.second - *mm.first) <= (6.0f * kDegToRad);
    }
    if (std::abs(innov) <= (cfg_.gate_deg * kDegToRad) || stable) {
      const float h_fused = wrap_angle(h_pred + cfg_.alpha * innov);
      yaw2_rad_ = wrap_angle(yaw1_rad - h_fused);
    } else {
      yaw2_rad_ = yaw2_pred;
    }
  } else {
    consist_buf_.clear();
    yaw2_rad_ = yaw2_pred;
  }

  hitch_rad_ = wrap_angle(yaw1_rad - yaw2_rad_);
  last_t_ = timestamp_s;
  last_yaw1_ = yaw1_rad;
  last_v_ = speed_mps;
  return hitch_rad_;
}

}  // namespace otmpc

#pragma once

#include <deque>
#include "otmpc/types.hpp"

namespace otmpc {

// Innovation-gated RK4 + LiDAR complementary observer for trailer hitch angle
// (hitch = yaw1 - yaw2 in radians). Rejects +/-65 deg LiDAR saturation glitches.
class TrailerHitchObserver {
 public:
  struct Config {
    float trailer_wheelbase = 8.095f;
    float hitch_offset = -0.326f;
    float lidar_sign = -1.0f;  // -1 when LiDAR measures (yaw2 - yaw1)
    float max_valid_deg = 58.0f;
    float gate_deg = 15.0f;
    float alpha = 0.20f;
  };

  TrailerHitchObserver() : cfg_() {}
  explicit TrailerHitchObserver(const Config& cfg) : cfg_(cfg) {}

  void Reset(float yaw1_rad, float lidar_angle_deg = 0.0f, int lidar_flag = 0);

  // Advance by one localization/LiDAR tick and return fused hitch = yaw1 - yaw2 (rad).
  float Update(double timestamp_s, float yaw1_rad, float speed_mps,
               float lidar_angle_deg, int lidar_flag);

  float hitch_rad() const { return hitch_rad_; }
  float yaw2_rad() const { return yaw2_rad_; }
  bool initialized() const { return initialized_; }

  static float StepTrailerRK4(float yaw1_start, float yaw1_end, float yaw2,
                              float v_avg, float dt, float trailer_wheelbase,
                              float hitch_offset);

 private:
  Config cfg_;
  bool initialized_ = false;
  double last_t_ = 0.0;
  float last_yaw1_ = 0.0f;
  float last_v_ = 0.0f;
  float yaw2_rad_ = 0.0f;
  float hitch_rad_ = 0.0f;
  std::deque<float> consist_buf_;
};

}  // namespace otmpc

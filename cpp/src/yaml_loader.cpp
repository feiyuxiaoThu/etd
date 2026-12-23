#include "otmpc/yaml_loader.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace otmpc {

namespace {

std::string Trim(const std::string& s) {
  const size_t b = s.find_first_not_of(" \t\r\n\"'");
  if (b == std::string::npos) return "";
  const size_t e = s.find_last_not_of(" \t\r\n\"'");
  return s.substr(b, e - b + 1);
}

bool ParseFloat(const std::string& s, float* out) {
  if (s.empty()) return false;
  char* end = nullptr;
  const float v = std::strtof(s.c_str(), &end);
  if (end == s.c_str() || !std::isfinite(v)) return false;
  *out = v;
  return true;
}

}  // namespace

bool LoadVehicleParamsFromYaml(const std::string& yaml_path, VehicleParams* out,
                               std::string* err_msg) {
  if (!out) return false;
  std::ifstream ifs(yaml_path);
  if (!ifs.is_open()) {
    if (err_msg) *err_msg = "Failed to open YAML file: " + yaml_path;
    return false;
  }

  *out = VehicleParams::Robotruck49t();
  std::unordered_map<std::string, float> kv;
  std::string line;
  while (std::getline(ifs, line)) {
    const size_t hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = Trim(line.substr(0, colon));
    const std::string val_str = Trim(line.substr(colon + 1));
    float val = 0.0f;
    if (!key.empty() && ParseFloat(val_str, &val)) {
      kv[key] = val;
    }
  }

  auto get = [&](const char* k, float* dst) {
    auto it = kv.find(k);
    if (it != kv.end()) *dst = it->second;
  };

  // Tractor geometry (HR vehicle_param.yaml keys)
  get("wheelbase", &out->tractor_wheelbase);
  get("tractor_wheelbase", &out->tractor_wheelbase);
  get("vehicle_length", &out->tractor_length);
  get("tractor_length", &out->tractor_length);
  get("vehicle_width", &out->tractor_width);
  get("tractor_width", &out->tractor_width);
  get("rear_overhang", &out->tractor_rear_overhang);
  get("tractor_rear_overhang", &out->tractor_rear_overhang);

  // Hitch & trailer geometry
  get("hitch_to_rear_axle", &out->hitch_offset);
  get("hitch_offset", &out->hitch_offset);
  get("trailer_length", &out->trailer_length);
  get("trailer_width", &out->trailer_width);
  get("trailer_wheelbase", &out->trailer_wheelbase);
  get("trailer_rear_overhang", &out->trailer_rear_overhang);

  if (kv.count("has_trailer")) {
    out->has_trailer = (kv["has_trailer"] > 0.5f);
  }

  // Steering & actuator lag
  if (kv.count("max_steer_angle") && kv.count("steer_ratio") &&
      kv["steer_ratio"] > 1e-3f) {
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    out->steer_max = (kv["max_steer_angle"] / kv["steer_ratio"]) * kDegToRad;
  }
  get("steer_max_rad", &out->steer_max);

  if (kv.count("steering_dead_time") || kv.count("steering_rise_time")) {
    const float dead = kv.count("steering_dead_time") ? kv["steering_dead_time"] : 0.1f;
    const float rise = kv.count("steering_rise_time") ? kv["steering_rise_time"] : 0.17f;
    out->tau_steer = dead + rise;
  }
  get("tau_steer", &out->tau_steer);
  get("tau_accel", &out->tau_accel);

  get("v_max", &out->v_max);
  get("a_min", &out->a_min);
  get("a_max", &out->a_max);
  get("a_lat_max", &out->a_lat_max);
  if (kv.count("max_hitch_angle_deg")) {
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    out->max_hitch_angle = kv["max_hitch_angle_deg"] * kDegToRad;
  }
  return true;
}

}  // namespace otmpc

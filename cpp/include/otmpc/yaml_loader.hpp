#pragma once

#include <string>
#include "otmpc/types.hpp"

namespace otmpc {

// Zero-dependency parser for HR robotruck vehicle_param.yaml.
// Starts from VehicleParams::Robotruck49t() defaults and overrides any keys found.
// Returns true if the file was opened and parsed successfully.
bool LoadVehicleParamsFromYaml(const std::string& yaml_path, VehicleParams* out,
                               std::string* err_msg = nullptr);

}  // namespace otmpc

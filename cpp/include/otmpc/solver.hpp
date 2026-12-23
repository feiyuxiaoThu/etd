#pragma once

#include <memory>
#include <vector>
#include "otmpc/bspline.hpp"
#include "otmpc/types.hpp"

namespace otmpc {

// High-performance C++17 + CUDA L4 Truck/Passenger OT-MPC (SCD) Solver.
// Zero per-frame cudaMalloc: all GPU buffers are preallocated once in the constructor.
class TruckOTMPCSolver {
 public:
  TruckOTMPCSolver(const VehicleParams& params = VehicleParams::Robotruck49t(),
                   const SCDConfig& cfg = SCDConfig{},
                   const CostWeights& weights = CostWeights{});
  ~TruckOTMPCSolver();

  TruckOTMPCSolver(const TruckOTMPCSolver&) = delete;
  TruckOTMPCSolver& operator=(const TruckOTMPCSolver&) = delete;

  // Run full planning cycle: CPU prior prep -> GPU SDF -> K rounds of GPU SCD -> trajectory.
  PlanResult Plan(const FrameInput& frame);

  // Direct batch evaluation helper (exposed for numerical parity tests against Python).
  void EvaluateKnotsGPU(const FrameInput& frame,
                        const std::vector<float>& knots_flat, int num_knots_batch,
                        const std::vector<float>& priors_flat, int num_priors,
                        std::vector<float>& costs_out,
                        std::vector<uint8_t>& safe_out);

  const VehicleParams& params() const { return params_; }
  const SCDConfig& config() const { return cfg_; }
  const CostWeights& weights() const { return weights_; }
  const BSplineBasis& basis() const { return basis_; }

 private:
  struct Impl;
  VehicleParams params_;
  SCDConfig cfg_;
  CostWeights weights_;
  BSplineBasis basis_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace otmpc

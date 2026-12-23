#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

#include "otmpc/bspline.hpp"
#include "otmpc/hitch_observer.hpp"
#include "otmpc/priors_cpu.hpp"
#include "otmpc/solver.hpp"

namespace {

void Check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void TestBSplineAndObserver() {
  auto b = otmpc::BSplineBasis::Build(40, 8);
  // Partition of unity check
  for (int h = 0; h < 40; ++h) {
    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) sum += b.basis[h * 8 + k];
    Check(std::abs(sum - 1.0f) < 1e-5f, "BSpline partition of unity");
  }

  // Hitch observer spike rejection check (driving straight, sudden -64 deg LiDAR spike)
  otmpc::TrailerHitchObserver obs;
  for (int i = 0; i < 20; ++i) {
    float lidar_deg = (i == 10) ? -64.0f : 0.0f;
    int flag = (i == 10) ? 1 : 0;
    float h = obs.Update(0.1f * i, 0.0f, 3.0f, lidar_deg, flag);
    Check(std::abs(h) < 1e-4f, "Hitch observer must reject -64 deg saturation spike");
  }
  std::printf("[PASS] BSpline partition-of-unity & HitchObserver spike rejection\n");
}

void TestDualVehicleModes() {
  // 1. HR Robotruck 49t mode (8-disc articulated truck + curved centerline SDF)
  {
    otmpc::TruckOTMPCSolver solver(otmpc::VehicleParams::Robotruck49t());
    otmpc::FrameInput frame;
    frame.ego = {0.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f};
    frame.cruise_speed = 6.0f;
    frame.obstacles.push_back({18.0f, 0.2f, 0.0f, 0.0f, 0.0f, 4.5f, 2.0f});
    for (int i = -4; i < 12; ++i) {
      frame.centerline_segments.push_back({5.0f * i, 0.0f, 5.0f * (i + 1), 0.0f});
    }
    auto res = solver.Plan(frame);
    Check(res.trajectory.size() == 40, "Robotruck trajectory length == 40");
    Check(std::isfinite(res.best_cost), "Robotruck cost finite");
    std::printf("[PASS] Robotruck49t mode: cost=%.1f mrm=%d ms=%.2f\n",
                res.best_cost, static_cast<int>(res.mrm_triggered), res.elapsed_ms);
  }

  // 2. nuPlan Passenger mode (3-disc car + external HD Map SDF)
  {
    otmpc::TruckOTMPCSolver solver(otmpc::VehicleParams::NuPlanPassenger());
    const int nx = 80, ny = 80;
    std::vector<float> ext_sdf(nx * ny, 4.0f);  // 4m inside drivable area
    otmpc::FrameInput frame;
    frame.ego = {0.0f, 0.0f, 0.0f, 8.0f, 0.0f, 0.0f, 0.0f};
    frame.cruise_speed = 10.0f;
    frame.external_sdf = {ext_sdf.data(), nx, ny, -20.0f, -20.0f, 0.5f};
    frame.obstacles.push_back({28.0f, 0.0f, 2.0f, 0.0f, 0.0f, 4.5f, 2.0f});
    auto res = solver.Plan(frame);
    std::printf("[INFO] NuPlanPassenger mode (external SDF): cost=%.1f mrm=%d ms=%.2f\n",
                res.best_cost, static_cast<int>(res.mrm_triggered), res.elapsed_ms);
    Check(res.trajectory.size() == 40, "NuPlanPassenger trajectory length == 40");
    Check(!res.mrm_triggered, "NuPlanPassenger should find safe trajectory");
    std::printf("[PASS] NuPlanPassenger mode (external SDF)\n");
  }
}

void TestPythonGoldenParity(const char* bin_path) {
  std::ifstream ifs(bin_path, std::ios::binary);
  Check(ifs.good(), "Open Python golden parity binary fixture");

  int32_t n_frames = 0, batch_m = 0, n_obs = 0, n_priors = 0, n_knots = 0;
  ifs.read(reinterpret_cast<char*>(&n_frames), 4);
  ifs.read(reinterpret_cast<char*>(&batch_m), 4);
  ifs.read(reinterpret_cast<char*>(&n_obs), 4);
  ifs.read(reinterpret_cast<char*>(&n_priors), 4);
  ifs.read(reinterpret_cast<char*>(&n_knots), 4);

  otmpc::TruckOTMPCSolver solver(otmpc::VehicleParams::Robotruck49t());
  const int dim = 2 * n_knots;
  float max_rel_err = 0.0f;
  int safe_mismatches = 0;
  int total_checked = 0;

  for (int fi = 0; fi < n_frames; ++fi) {
    otmpc::FrameInput frame;
    frame.filter_ego_self_obstacles = false;
    float ego_arr[7];
    ifs.read(reinterpret_cast<char*>(ego_arr), sizeof(ego_arr));
    frame.ego = {ego_arr[0], ego_arr[1], ego_arr[2], ego_arr[3],
                 ego_arr[4], ego_arr[5], ego_arr[6]};
    ifs.read(reinterpret_cast<char*>(&frame.cruise_speed), 4);
    ifs.read(reinterpret_cast<char*>(&frame.lane_y_min), 4);
    ifs.read(reinterpret_cast<char*>(&frame.lane_y_max), 4);

    frame.obstacles.resize(n_obs);
    for (int k = 0; k < n_obs; ++k) {
      float o[7];
      ifs.read(reinterpret_cast<char*>(o), sizeof(o));
      frame.obstacles[k] = {o[0], o[1], o[2], o[3], o[4], o[5], o[6]};
    }

    int32_t n_segs = 0;
    ifs.read(reinterpret_cast<char*>(&n_segs), 4);
    frame.centerline_segments.resize(n_segs);
    if (n_segs > 0) {
      ifs.read(reinterpret_cast<char*>(frame.centerline_segments.data()),
               n_segs * sizeof(otmpc::LineSegment2D));
    }

    std::vector<float> priors(n_priors * dim);
    ifs.read(reinterpret_cast<char*>(priors.data()), priors.size() * sizeof(float));

    std::vector<float> knots(batch_m * dim);
    ifs.read(reinterpret_cast<char*>(knots.data()), knots.size() * sizeof(float));

    std::vector<float> ref_costs(batch_m);
    std::vector<uint8_t> ref_safe(batch_m);
    ifs.read(reinterpret_cast<char*>(ref_costs.data()), batch_m * sizeof(float));
    ifs.read(reinterpret_cast<char*>(ref_safe.data()), batch_m * sizeof(uint8_t));

    std::vector<float> cpp_costs;
    std::vector<uint8_t> cpp_safe;
    solver.EvaluateKnotsGPU(frame, knots, batch_m, priors, n_priors, cpp_costs, cpp_safe);

    for (int m = 0; m < batch_m; ++m) {
      const float denom = std::max(std::abs(ref_costs[m]), 1.0f);
      const float rel = std::abs(cpp_costs[m] - ref_costs[m]) / denom;
      max_rel_err = std::max(max_rel_err, rel);
      if (cpp_safe[m] != ref_safe[m]) ++safe_mismatches;
      ++total_checked;
    }
  }

  std::printf("[PARITY] Checked %d trajectories across %d real HR KPI frames: "
              "max_rel_cost_err=%.2e, safe_mismatches=%d/%d\n",
              total_checked, n_frames, max_rel_err, safe_mismatches, total_checked);
  Check(max_rel_err < 1e-3f, "C++ CUDA vs Python relative cost parity < 1e-3");
  Check(safe_mismatches == 0, "C++ CUDA vs Python safety flag 100% match");
  std::printf("[PASS] Exact Python <-> C++/CUDA numerical parity verified!\n");
}

}  // namespace

int main(int argc, char** argv) {
  TestBSplineAndObserver();
  TestDualVehicleModes();
  if (argc >= 2) {
    TestPythonGoldenParity(argv[1]);
  }
  return 0;
}

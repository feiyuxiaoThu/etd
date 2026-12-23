#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>

#include "otmpc/solver.hpp"

namespace {

otmpc::FrameInput MakeSyntheticTruckKPIFrame(int idx) {
  otmpc::FrameInput f;
  f.ego = {0.0f, 0.0f, 0.0f, 4.5f + 0.02f * (idx % 50), 0.1f, 0.0f,
           -0.12f * ((idx % 7) - 3)};
  f.cruise_speed = 6.0f;

  // 8x0.5s GuardModel E2E prior
  otmpc::E2EPriorTrajectory gm;
  for (int i = 1; i <= 8; ++i) {
    const float t = 0.5f * i;
    gm.rel_times_s.push_back(t);
    gm.points.push_back({5.0f * t, 0.05f * t * t, 0.02f * t, 5.2f});
  }
  f.e2e_priors.push_back(gm);

  // 16 dynamic OBB obstacles
  for (int k = 0; k < 16; ++k) {
    f.obstacles.push_back({
        10.0f + 3.5f * k,
        (k % 2 == 0) ? 3.8f : -3.8f,
        (k % 3 == 0) ? 1.5f : 0.0f,
        0.0f,
        0.05f * ((k % 3) - 1),
        4.5f,
        2.2f,
    });
  }

  // 3 curved lanes x 23 segments = 69 segments
  for (int lane = -1; lane <= 1; ++lane) {
    for (int s = 0; s < 23; ++s) {
      const float x0 = -20.0f + 3.5f * s;
      const float x1 = x0 + 3.5f;
      const float y0 = 3.75f * lane + 0.002f * x0 * x0;
      const float y1 = 3.75f * lane + 0.002f * x1 * x1;
      f.centerline_segments.push_back({x0, y0, x1, y1});
    }
  }
  return f;
}

void RunBench(const char* name, const otmpc::VehicleParams& params,
              const otmpc::SCDConfig& cfg, int n_frames) {
  otmpc::TruckOTMPCSolver solver(params, cfg);
  std::vector<otmpc::FrameInput> frames;
  frames.reserve(n_frames);
  for (int i = 0; i < n_frames; ++i) frames.push_back(MakeSyntheticTruckKPIFrame(i));

  // Warmup 10 frames
  for (int i = 0; i < 10; ++i) solver.Plan(frames[i % n_frames]);

  std::vector<float> times;
  times.reserve(n_frames);
  int mrms = 0;
  for (int i = 0; i < n_frames; ++i) {
    auto res = solver.Plan(frames[i]);
    times.push_back(res.elapsed_ms);
    mrms += res.mrm_triggered ? 1 : 0;
  }
  std::sort(times.begin(), times.end());
  const float mean_ms =
      std::accumulate(times.begin(), times.end(), 0.0f) / static_cast<float>(n_frames);
  const float p50_ms = times[n_frames / 2];
  const float p95_ms = times[static_cast<int>(0.95f * n_frames)];
  const float hz = 1000.0f / mean_ms;
  std::printf("%-24s N=%3d  mean=%6.2f ms  p50=%6.2f ms  p95=%6.2f ms  (%5.0f Hz)  mrm=%d\n",
              name, n_frames, mean_ms, p50_ms, p95_ms, hz, mrms);
}

}  // namespace

int main() {
  const int N = 120;
  std::printf("=== C++17 + CUDA 12.6 Truck OT-MPC End-to-End Latency Benchmark ===\n");
  {
    otmpc::SCDConfig cfg;
    cfg.n_proposals = 128;
    cfg.n_iterations = 2;
    RunBench("Robotruck OTMPC(128x2)", otmpc::VehicleParams::Robotruck49t(), cfg, N);
  }
  {
    otmpc::SCDConfig cfg;
    cfg.n_proposals = 128;
    cfg.n_iterations = 4;
    RunBench("Robotruck OTMPC(128x4)", otmpc::VehicleParams::Robotruck49t(), cfg, N);
  }
  {
    otmpc::SCDConfig cfg;
    cfg.n_proposals = 512;
    cfg.n_iterations = 4;
    RunBench("Robotruck OTMPC(512x4)", otmpc::VehicleParams::Robotruck49t(), cfg, N);
  }
  {
    otmpc::SCDConfig cfg;
    cfg.n_proposals = 128;
    cfg.n_iterations = 4;
    RunBench("NuPlanCar OTMPC(128x4)", otmpc::VehicleParams::NuPlanPassenger(), cfg, N);
  }
  return 0;
}

#include "otmpc/priors_cpu.hpp"

#include <algorithm>
#include <cmath>
#include "otmpc/hitch_observer.hpp"

namespace otmpc {

namespace {

float Interp1D(float tq, const std::vector<float>& ts,
               const std::vector<float>& ys) {
  if (ts.empty()) return 0.0f;
  if (tq <= ts.front()) return ys.front();
  if (tq >= ts.back()) return ys.back();
  auto it = std::upper_bound(ts.begin(), ts.end(), tq);
  const size_t hi = static_cast<size_t>(it - ts.begin());
  const size_t lo = hi - 1;
  const float denom = std::max(ts[hi] - ts[lo], 1e-6f);
  const float frac = (tq - ts[lo]) / denom;
  return ys[lo] + frac * (ys[hi] - ys[lo]);
}

}  // namespace

EgoState7D StepStateCPU(const EgoState7D& s, float u0, float u1,
                        const VehicleParams& p) {
  u0 = std::max(-1.0f, std::min(1.0f, u0));
  u1 = std::max(-1.0f, std::min(1.0f, u1));
  const float a_cmd = (u0 >= 0.0f) ? (u0 * p.a_max) : (u0 * (-p.a_min));
  const float steer_cmd = u1 * p.steer_max;

  const float aa = std::min(1.0f, p.dt / std::max(p.tau_accel, 1e-4f));
  const float as = std::min(1.0f, p.dt / std::max(p.tau_steer, 1e-4f));

  EgoState7D nxt;
  nxt.a = std::max(p.a_min, std::min(p.a_max, s.a + aa * (a_cmd - s.a)));
  nxt.steer = std::max(-p.steer_max,
                       std::min(p.steer_max, s.steer + as * (steer_cmd - s.steer)));
  nxt.v = std::max(p.v_min, std::min(p.v_max, s.v + p.dt * nxt.a));

  const float v_mid = 0.5f * (s.v + nxt.v);
  const float tan_s = std::tan(nxt.steer);
  const float yaw_mid = s.yaw1 + 0.5f * p.dt * v_mid / p.tractor_wheelbase * tan_s;

  nxt.px = s.px + p.dt * v_mid * std::cos(yaw_mid);
  nxt.py = s.py + p.dt * v_mid * std::sin(yaw_mid);
  nxt.yaw1 = wrap_angle(s.yaw1 + p.dt * nxt.v / p.tractor_wheelbase * tan_s);
  nxt.yaw2 = p.has_trailer
                 ? TrailerHitchObserver::StepTrailerRK4(
                       s.yaw1, nxt.yaw1, s.yaw2, v_mid, p.dt,
                       p.trailer_wheelbase, p.hitch_offset)
                 : nxt.yaw1;
  return nxt;
}

std::vector<TrajectoryPoint> RolloutTrajectoryCPU(
    const EgoState7D& start, const float* controls_h2, int horizon,
    const VehicleParams& p) {
  std::vector<TrajectoryPoint> traj;
  traj.reserve(horizon);
  EgoState7D s = start;
  for (int t = 0; t < horizon; ++t) {
    s = StepStateCPU(s, controls_h2[2 * t], controls_h2[2 * t + 1], p);
    TrajectoryPoint pt;
    pt.t = static_cast<float>(t + 1) * p.dt;
    pt.x = s.px;
    pt.y = s.py;
    pt.yaw = s.yaw1;
    pt.v = s.v;
    pt.a = s.a;
    pt.kappa = std::tan(s.steer) / p.tractor_wheelbase;
    pt.trailer_yaw = s.yaw2;
    traj.push_back(pt);
  }
  return traj;
}

int FilterEgoSelfObstaclesCPU(const EgoState7D& ego, const VehicleParams& p,
                              std::vector<ObstacleOBB>& obstacles) {
  const auto trc_x = p.tractor_disc_x();
  const auto trl_s = p.trailer_disc_s();
  const float c1 = std::cos(ego.yaw1);
  const float s1 = std::sin(ego.yaw1);
  const float c2 = std::cos(ego.yaw2);
  const float s2 = std::sin(ego.yaw2);
  const float hx = ego.px - p.hitch_offset * c1;
  const float hy = ego.py - p.hitch_offset * s1;

  const int n_discs = p.has_trailer ? 8 : 3;
  float disc_x[8], disc_y[8], disc_r[8];
  for (int i = 0; i < 3; ++i) {
    disc_x[i] = ego.px + trc_x[i] * c1;
    disc_y[i] = ego.py + trc_x[i] * s1;
    disc_r[i] = p.tractor_disc_radius();
  }
  if (p.has_trailer) {
    for (int i = 0; i < 5; ++i) {
      disc_x[3 + i] = hx - trl_s[i] * c2;
      disc_y[3 + i] = hy - trl_s[i] * s2;
      disc_r[3 + i] = p.trailer_disc_radius();
    }
  }

  int filtered = 0;
  for (auto& o : obstacles) {
    if (o.x > 500.0f || o.y > 500.0f) continue;
    const float co = std::cos(o.yaw);
    const float so = std::sin(o.yaw);
    const float ohx = 0.5f * std::max(o.length, 0.3f);
    const float ohy = 0.5f * std::max(o.width, 0.3f);

    float min_gap = 1e6f;
    for (int d = 0; d < n_discs; ++d) {
      const float dx = disc_x[d] - o.x;
      const float dy = disc_y[d] - o.y;
      const float lx = dx * co + dy * so;
      const float ly = -dx * so + dy * co;
      const float qx = std::abs(lx) - ohx;
      const float qy = std::abs(ly) - ohy;
      const float out = std::hypot(std::max(qx, 0.0f), std::max(qy, 0.0f));
      const float ins = std::min(std::max(qx, qy), 0.0f);
      min_gap = std::min(min_gap, (out + ins) - disc_r[d]);
    }
    const float rel_speed = std::hypot(o.vx, o.vy);
    if (min_gap < 0.05f && rel_speed < 2.0f) {
      o.x = 1e4f;
      o.y = 1e4f;
      o.vx = 0.0f;
      o.vy = 0.0f;
      ++filtered;
    }
  }
  return filtered;
}

void BuildPriorsCPU(const FrameInput& frame, const VehicleParams& p,
                    const BSplineBasis& basis,
                    std::vector<float>& priors_flat_out,
                    int& num_priors_out,
                    std::vector<float>& mrm_knot_out) {
  const int h = basis.horizon;
  const int d = 2 * basis.n_knots;
  priors_flat_out.clear();
  std::vector<float> ctrls(h * 2);
  std::vector<float> knot_tmp(d);

  // 1. Convert all supplied E2E prior trajectories via pure-pursuit tracker
  for (const auto& e2e : frame.e2e_priors) {
    if (e2e.points.empty() || e2e.points.size() != e2e.rel_times_s.size()) continue;
    std::vector<float> ts(e2e.points.size() + 1);
    std::vector<float> xs(e2e.points.size() + 1);
    std::vector<float> ys(e2e.points.size() + 1);
    std::vector<float> vs(e2e.points.size() + 1);
    ts[0] = 0.0f;
    xs[0] = frame.ego.px;
    ys[0] = frame.ego.py;
    vs[0] = frame.ego.v;
    for (size_t i = 0; i < e2e.points.size(); ++i) {
      ts[i + 1] = e2e.rel_times_s[i];
      xs[i + 1] = e2e.points[i].x;
      ys[i + 1] = e2e.points[i].y;
      vs[i + 1] = e2e.points[i].v;
    }

    EgoState7D s = frame.ego;
    for (int t = 0; t < h; ++t) {
      const float t_cur = static_cast<float>(t + 1) * p.dt;
      const float ref_x = Interp1D(t_cur + 0.8f, ts, xs);
      const float ref_y = Interp1D(t_cur + 0.8f, ts, ys);
      const float ref_v = Interp1D(t_cur, ts, vs);

      const float a_des = std::max(p.a_min, std::min(p.a_max, 0.9f * (ref_v - s.v)));
      const float u0 = (a_des >= 0.0f) ? (a_des / p.a_max) : (a_des / (-p.a_min));
      const float dx = ref_x - s.px;
      const float dy = ref_y - s.py;
      const float dist = std::max(std::hypot(dx, dy), 6.0f);
      const float alpha = wrap_angle(std::atan2(dy, dx) - s.yaw1);
      const float st_des = std::atan2(2.0f * p.tractor_wheelbase * std::sin(alpha), dist);
      const float u1 = std::max(-1.0f, std::min(1.0f, st_des / p.steer_max));
      ctrls[2 * t] = std::max(-1.0f, std::min(1.0f, u0));
      ctrls[2 * t + 1] = u1;
      s = StepStateCPU(s, ctrls[2 * t], ctrls[2 * t + 1], p);
    }
    basis.Fit(ctrls.data(), knot_tmp.data());
    priors_flat_out.insert(priors_flat_out.end(), knot_tmp.begin(), knot_tmp.end());
  }

  // 2. Always build deterministic MRM brake knot (+ optional 4 rule priors)
  const float pad = p.tractor_disc_radius() + 0.3f;
  const float cur_y = std::max(frame.lane_y_min + pad,
                               std::min(frame.lane_y_max - pad, frame.ego.py));
  struct RuleTarget {
    float ty;
    float tv;
    bool force_brake;
  };
  const std::vector<RuleTarget> targets = frame.include_rule_priors
      ? std::vector<RuleTarget>{
            {cur_y, frame.cruise_speed, false},
            {cur_y, 0.5f * frame.cruise_speed, false},
            {std::min(cur_y + 3.5f, frame.lane_y_max - pad), 0.9f * frame.cruise_speed, false},
            {std::max(cur_y - 3.5f, frame.lane_y_min + pad), 0.9f * frame.cruise_speed, false},
            {cur_y, 0.0f, true},
        }
      : std::vector<RuleTarget>{{cur_y, 0.0f, true}};

  for (const auto& tg : targets) {
    EgoState7D s = frame.ego;
    for (int t = 0; t < h; ++t) {
      const float a_des = std::max(p.a_min, std::min(p.a_max, 0.8f * (tg.tv - s.v)));
      const float u0 = tg.force_brake
                           ? -1.0f
                           : ((a_des >= 0.0f) ? (a_des / p.a_max) : (a_des / (-p.a_min)));
      const float dyaw = std::max(-0.32f, std::min(0.32f, 0.11f * (tg.ty - s.py)));
      const float st_des = std::max(-p.steer_max,
                                    std::min(p.steer_max, 1.6f * (dyaw - s.yaw1)));
      const float u1 = st_des / p.steer_max;
      ctrls[2 * t] = std::max(-1.0f, std::min(1.0f, u0));
      ctrls[2 * t + 1] = std::max(-1.0f, std::min(1.0f, u1));
      s = StepStateCPU(s, ctrls[2 * t], ctrls[2 * t + 1], p);
    }
    basis.Fit(ctrls.data(), knot_tmp.data());
    if (tg.force_brake) {
      mrm_knot_out = knot_tmp;
    }
    if (frame.include_rule_priors || priors_flat_out.empty()) {
      priors_flat_out.insert(priors_flat_out.end(), knot_tmp.begin(), knot_tmp.end());
    }
  }

  num_priors_out = static_cast<int>(priors_flat_out.size()) / d;
}

}  // namespace otmpc

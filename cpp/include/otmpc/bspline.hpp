#pragma once

#include <vector>

namespace otmpc {

struct BSplineBasis {
  int horizon = 0;
  int n_knots = 0;
  std::vector<float> basis;  // Row-major (horizon, n_knots)
  std::vector<float> pinv;   // Row-major (n_knots, horizon)

  static BSplineBasis Build(int horizon, int n_knots);

  // Decode knots (2 * n_knots) -> controls (horizon * 2)
  void Decode(const float* knots, float* controls_out) const;

  // Least-squares fit controls (horizon * 2) -> knots (2 * n_knots), clipped to [-1, 1]
  void Fit(const float* controls, float* knots_out) const;
};

}  // namespace otmpc

#include "otmpc/bspline.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace otmpc {

namespace {

// Solve symmetric positive-definite linear system (K x K) via Gauss-Jordan with pivoting.
bool InvertMatrix(int n, std::vector<double>& a, std::vector<double>& inv) {
  inv.assign(n * n, 0.0);
  for (int i = 0; i < n; ++i) inv[i * n + i] = 1.0;

  for (int col = 0; col < n; ++col) {
    int pivot = col;
    double best = std::abs(a[col * n + col]);
    for (int r = col + 1; r < n; ++r) {
      double val = std::abs(a[r * n + col]);
      if (val > best) {
        best = val;
        pivot = r;
      }
    }
    if (best < 1e-12) return false;
    if (pivot != col) {
      for (int c = 0; c < n; ++c) {
        std::swap(a[col * n + c], a[pivot * n + c]);
        std::swap(inv[col * n + c], inv[pivot * n + c]);
      }
    }
    const double diag = a[col * n + col];
    for (int c = 0; c < n; ++c) {
      a[col * n + c] /= diag;
      inv[col * n + c] /= diag;
    }
    for (int r = 0; r < n; ++r) {
      if (r == col) continue;
      const double f = a[r * n + col];
      for (int c = 0; c < n; ++c) {
        a[r * n + c] -= f * a[col * n + c];
        inv[r * n + c] -= f * inv[col * n + c];
      }
    }
  }
  return true;
}

}  // namespace

BSplineBasis BSplineBasis::Build(int horizon, int n_knots) {
  if (horizon < 1 || n_knots < 1) {
    throw std::invalid_argument("BSplineBasis: horizon and n_knots must be >= 1");
  }
  BSplineBasis out;
  out.horizon = horizon;
  out.n_knots = n_knots;
  out.basis.assign(horizon * n_knots, 0.0f);
  out.pinv.assign(n_knots * horizon, 0.0f);

  if (n_knots == 1) {
    std::fill(out.basis.begin(), out.basis.end(), 1.0f);
    std::fill(out.pinv.begin(), out.pinv.end(), 1.0f / static_cast<float>(horizon));
    return out;
  }

  const int degree = std::min(3, n_knots - 1);
  const int n_internal = n_knots - degree - 1;
  std::vector<double> knots;
  knots.reserve(n_knots + degree + 1);
  for (int i = 0; i <= degree; ++i) knots.push_back(0.0);
  for (int i = 1; i <= n_internal; ++i) {
    knots.push_back(static_cast<double>(i) / static_cast<double>(n_internal + 1));
  }
  for (int i = 0; i <= degree; ++i) knots.push_back(1.0);

  const int n_spans = static_cast<int>(knots.size()) - 1;
  std::vector<double> t_eval(horizon);
  for (int h = 0; h < horizon; ++h) {
    double t = (horizon == 1) ? 0.0 : static_cast<double>(h) / static_cast<double>(horizon - 1);
    t_eval[h] = (t >= 1.0) ? (1.0 - 1e-6) : t;
  }

  std::vector<double> cur(horizon * n_spans, 0.0);
  for (int h = 0; h < horizon; ++h) {
    for (int i = 0; i < n_spans; ++i) {
      if (t_eval[h] >= knots[i] && t_eval[h] < knots[i + 1]) {
        cur[h * n_spans + i] = 1.0;
      }
    }
  }

  int cur_cols = n_spans;
  for (int deg = 1; deg <= degree; ++deg) {
    const int next_cols = n_spans - deg;
    std::vector<double> nxt(horizon * next_cols, 0.0);
    for (int i = 0; i < next_cols; ++i) {
      const double d1 = knots[i + deg] - knots[i];
      const double d2 = knots[i + deg + 1] - knots[i + 1];
      for (int h = 0; h < horizon; ++h) {
        double val = 0.0;
        if (d1 > 0.0) {
          val += ((t_eval[h] - knots[i]) / d1) * cur[h * cur_cols + i];
        }
        if (d2 > 0.0) {
          val += ((knots[i + deg + 1] - t_eval[h]) / d2) * cur[h * cur_cols + (i + 1)];
        }
        nxt[h * next_cols + i] = val;
      }
    }
    cur.swap(nxt);
    cur_cols = next_cols;
  }

  // Enforce partition of unity
  for (int h = 0; h < horizon; ++h) {
    double sum = 0.0;
    for (int k = 0; k < n_knots; ++k) sum += cur[h * n_knots + k];
    sum = std::max(sum, 1e-8);
    for (int k = 0; k < n_knots; ++k) {
      out.basis[h * n_knots + k] = static_cast<float>(cur[h * n_knots + k] / sum);
    }
  }

  // Compute Moore-Penrose pseudoinverse: pinv = (B^T B)^{-1} B^T
  std::vector<double> btb(n_knots * n_knots, 0.0);
  for (int i = 0; i < n_knots; ++i) {
    for (int j = 0; j < n_knots; ++j) {
      double acc = 0.0;
      for (int h = 0; h < horizon; ++h) {
        acc += static_cast<double>(out.basis[h * n_knots + i]) *
               static_cast<double>(out.basis[h * n_knots + j]);
      }
      btb[i * n_knots + j] = acc + ((i == j) ? 1e-9 : 0.0);
    }
  }
  std::vector<double> btb_inv;
  if (!InvertMatrix(n_knots, btb, btb_inv)) {
    throw std::runtime_error("BSplineBasis: failed to invert B^T B");
  }
  for (int k = 0; k < n_knots; ++k) {
    for (int h = 0; h < horizon; ++h) {
      double acc = 0.0;
      for (int j = 0; j < n_knots; ++j) {
        acc += btb_inv[k * n_knots + j] * static_cast<double>(out.basis[h * n_knots + j]);
      }
      out.pinv[k * horizon + h] = static_cast<float>(acc);
    }
  }
  return out;
}

void BSplineBasis::Decode(const float* knots, float* controls_out) const {
  for (int h = 0; h < horizon; ++h) {
    float u0 = 0.0f;
    float u1 = 0.0f;
    const float* row = &basis[h * n_knots];
    for (int k = 0; k < n_knots; ++k) {
      const float b = row[k];
      u0 += b * knots[2 * k];
      u1 += b * knots[2 * k + 1];
    }
    controls_out[2 * h] = u0;
    controls_out[2 * h + 1] = u1;
  }
}

void BSplineBasis::Fit(const float* controls, float* knots_out) const {
  for (int k = 0; k < n_knots; ++k) {
    float c0 = 0.0f;
    float c1 = 0.0f;
    const float* row = &pinv[k * horizon];
    for (int h = 0; h < horizon; ++h) {
      const float p = row[h];
      c0 += p * controls[2 * h];
      c1 += p * controls[2 * h + 1];
    }
    knots_out[2 * k] = std::max(-1.0f, std::min(1.0f, c0));
    knots_out[2 * k + 1] = std::max(-1.0f, std::min(1.0f, c1));
  }
}

}  // namespace otmpc

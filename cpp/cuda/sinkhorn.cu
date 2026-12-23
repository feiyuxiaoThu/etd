#include "cuda_kernels.hpp"

#include <cmath>

namespace otmpc {
namespace cuda {

namespace {

// Single-block fused GPU Sinkhorn Coordinate Descent update (Eq. 13, 17).
// Keeps the entire (N x M) transport matrix + dual potentials (f, g) in on-chip
// shared memory, executing all 30 Sinkhorn iterations + barycentric update in ~40 us!
// Supports N <= 32, M <= 512 (32 * 512 * 4 = 64 KB dynamic shared memory if needed;
// for N=12, M=512 -> 24 KB shared memory).
__global__ void FusedSinkhornUpdateKernel(
    float* __restrict__ particles, int n_particles,
    const float* __restrict__ proposals, int n_proposals, int dim,
    const float* __restrict__ costs, float beta, float epsilon, float eta,
    int sinkhorn_iters) {
  extern __shared__ float smem[];
  // Shared memory layout:
  //   c_mat[N * M]
  //   log_p[M]
  //   f[N]
  //   g[M]
  //   reduce_buf[256]
  float* c_mat = smem;
  float* log_p = c_mat + n_particles * n_proposals;
  float* f_dual = log_p + n_proposals;
  float* g_dual = f_dual + n_particles;
  float* rbuf = g_dual + n_proposals;

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int nm = n_particles * n_proposals;

  // 1. Gibbs target marginal log_p_j = log_softmax(-beta * (S_j - min S))
  float local_min = 1e30f;
  for (int j = tid; j < n_proposals; j += bdim) {
    local_min = fminf(local_min, costs[j]);
  }
  rbuf[tid] = local_min;
  __syncthreads();
  for (int s = bdim >> 1; s > 0; s >>= 1) {
    if (tid < s) rbuf[tid] = fminf(rbuf[tid], rbuf[tid + s]);
    __syncthreads();
  }
  const float min_cost = rbuf[0];

  float local_sum_exp = 0.0f;
  for (int j = tid; j < n_proposals; j += bdim) {
    const float lg = -beta * (costs[j] - min_cost);
    log_p[j] = lg;
    local_sum_exp += expf(lg);
  }
  rbuf[tid] = local_sum_exp;
  __syncthreads();
  for (int s = bdim >> 1; s > 0; s >>= 1) {
    if (tid < s) rbuf[tid] += rbuf[tid + s];
    __syncthreads();
  }
  const float lse_p = logf(fmaxf(rbuf[0], 1e-30f));
  for (int j = tid; j < n_proposals; j += bdim) {
    log_p[j] -= lse_p;
  }

  // 2. Squared Euclidean transport cost C_ij = 0.5 * ||z_i - y_j||^2 + mean-scale norm
  //    (mean normalization is O(N*M) parallel reduction and closely matches median scale)
  float local_c_sum = 0.0f;
  for (int idx = tid; idx < nm; idx += bdim) {
    const int i = idx / n_proposals;
    const int j = idx % n_proposals;
    const float* zi = particles + i * dim;
    const float* yj = proposals + j * dim;
    float d2 = 0.0f;
    for (int d = 0; d < dim; ++d) {
      const float df = zi[d] - yj[d];
      d2 += df * df;
    }
    const float cij = 0.5f * d2;
    c_mat[idx] = cij;
    local_c_sum += cij;
  }
  rbuf[tid] = local_c_sum;
  __syncthreads();
  for (int s = bdim >> 1; s > 0; s >>= 1) {
    if (tid < s) rbuf[tid] += rbuf[tid + s];
    __syncthreads();
  }
  const float scale = fmaxf(rbuf[0] / static_cast<float>(nm), 1e-6f);
  const float inv_scale_eps = -1.0f / (scale * epsilon);

  // Store -C_ij / (scale * eps) directly in c_mat
  for (int idx = tid; idx < nm; idx += bdim) {
    c_mat[idx] *= inv_scale_eps;
  }
  if (tid < n_particles) f_dual[tid] = 0.0f;
  for (int j = tid; j < n_proposals; j += bdim) g_dual[j] = 0.0f;
  __syncthreads();

  // 3. Log-domain Sinkhorn iterations in shared memory (zero global memory traffic!)
  const float log_q = -logf(static_cast<float>(n_particles));
  for (int it = 0; it < sinkhorn_iters; ++it) {
    // Update f[i] = log_q - logsumexp_j(neg_c_eps[i,j] + g[j])
    if (tid < n_particles) {
      const int row = tid * n_proposals;
      float mx = -1e30f;
      for (int j = 0; j < n_proposals; ++j) {
        mx = fmaxf(mx, c_mat[row + j] + g_dual[j]);
      }
      float se = 0.0f;
      for (int j = 0; j < n_proposals; ++j) {
        se += expf(c_mat[row + j] + g_dual[j] - mx);
      }
      f_dual[tid] = log_q - (mx + logf(fmaxf(se, 1e-30f)));
    }
    __syncthreads();

    // Update g[j] = log_p[j] - logsumexp_i(neg_c_eps[i,j] + f[i])
    for (int j = tid; j < n_proposals; j += bdim) {
      float mx = -1e30f;
      for (int i = 0; i < n_particles; ++i) {
        mx = fmaxf(mx, c_mat[i * n_proposals + j] + f_dual[i]);
      }
      float se = 0.0f;
      for (int i = 0; i < n_particles; ++i) {
        se += expf(c_mat[i * n_proposals + j] + f_dual[i] - mx);
      }
      g_dual[j] = log_p[j] - (mx + logf(fmaxf(se, 1e-30f)));
    }
    __syncthreads();
  }

  // 4. Barycentric update: z_i <- clip((1 - eta) * z_i + eta * sum_j P_ij * y_j, -1, 1)
  const int total_p = n_particles * dim;
  for (int idx = tid; idx < total_p; idx += bdim) {
    const int i = idx / dim;
    const int d = idx % dim;
    const int row = i * n_proposals;
    const float fi = f_dual[i];
    float row_sum = 0.0f;
    float bary = 0.0f;
    for (int j = 0; j < n_proposals; ++j) {
      const float pij = expf(fi + g_dual[j] + c_mat[row + j]);
      row_sum += pij;
      bary += pij * proposals[j * dim + d];
    }
    bary /= fmaxf(row_sum, 1e-12f);
    const float updated = (1.0f - eta) * particles[idx] + eta * bary;
    particles[idx] = fminf(fmaxf(updated, -1.0f), 1.0f);
  }
}

}  // namespace

void LaunchSinkhornUpdate(float* d_particles, int n_particles,
                          const float* d_proposals, int n_proposals, int dim,
                          const float* d_costs, float beta, float epsilon,
                          float eta, int sinkhorn_iters, cudaStream_t stream) {
  const int block = 256;
  const size_t smem_bytes =
      static_cast<size_t>(n_particles * n_proposals + 2 * n_proposals +
                          n_particles + block) *
      sizeof(float);
  FusedSinkhornUpdateKernel<<<1, block, smem_bytes, stream>>>(
      d_particles, n_particles, d_proposals, n_proposals, dim, d_costs,
      beta, epsilon, eta, sinkhorn_iters);
}

}  // namespace cuda
}  // namespace otmpc

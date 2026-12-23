#include "cuda_kernels.hpp"

#include <cmath>

namespace otmpc {
namespace cuda {

namespace {

__global__ void CorridorSDFKernel(const LineSegment2D* __restrict__ segs,
                                  int num_segs, float* __restrict__ sdf,
                                  int nx, int ny, float x_min, float y_min,
                                  float res, float lane_half_width) {
  const int iy = blockIdx.x * blockDim.x + threadIdx.x;
  const int ix = blockIdx.y * blockDim.y + threadIdx.y;
  if (ix >= nx || iy >= ny) return;

  const float gx = x_min + (static_cast<float>(ix) + 0.5f) * res;
  const float gy = y_min + (static_cast<float>(iy) + 0.5f) * res;

  float min_d2 = 1e12f;
  for (int s = 0; s < num_segs; ++s) {
    const LineSegment2D seg = segs[s];
    const float abx = seg.x1 - seg.x0;
    const float aby = seg.y1 - seg.y0;
    const float ab2 = fmaxf(abx * abx + aby * aby, 1e-6f);
    const float px = gx - seg.x0;
    const float py = gy - seg.y0;
    const float t = fminf(fmaxf((px * abx + py * aby) / ab2, 0.0f), 1.0f);
    const float dx = px - t * abx;
    const float dy = py - t * aby;
    min_d2 = fminf(min_d2, dx * dx + dy * dy);
  }
  sdf[ix * ny + iy] = lane_half_width - sqrtf(min_d2);
}

// Lightweight Philox-like hash PRNG for deterministic per-thread Gaussian sampling.
__device__ __forceinline__ float RandNormal(uint32_t seed, uint32_t idx) {
  auto hash32 = [](uint32_t x) -> uint32_t {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  };
  const uint32_t h1 = hash32(seed ^ (idx * 2654435761u + 1u));
  const uint32_t h2 = hash32(seed ^ (idx * 2246822519u + 3266489917u));
  const float u1 = fmaxf((static_cast<float>(h1 & 0x00FFFFFFu) + 0.5f) / 16777216.0f, 1e-7f);
  const float u2 = (static_cast<float>(h2 & 0x00FFFFFFu) + 0.5f) / 16777216.0f;
  return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
}

__global__ void SampleProposalsKernel(
    const float* __restrict__ particles, int n_particles,
    const float* __restrict__ priors, int n_priors,
    float* __restrict__ proposals, int n_proposals, int m_global, int dim,
    float sigma, float global_sigma, uint32_t seed, int iter_idx) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n_proposals * dim;
  if (tid >= total) return;

  const int j = tid / dim;
  const int c = tid % dim;
  const int m_local = n_proposals - m_global;
  const uint32_t rng_seed = seed + static_cast<uint32_t>(iter_idx) * 999983u + 17u;
  const float z = RandNormal(rng_seed, static_cast<uint32_t>(tid));

  if (j < m_local) {
    const int p_i = j % n_particles;
    proposals[tid] = particles[p_i * dim + c] + sigma * z;
  } else {
    const int g_i = (j - m_local) % n_priors;
    proposals[tid] = priors[g_i * dim + c] + global_sigma * z;
  }
}

}  // namespace

void LaunchCorridorSDF(const LineSegment2D* d_segs, int num_segs,
                       float* d_sdf, int nx, int ny,
                       float x_min, float y_min, float res,
                       float lane_half_width, cudaStream_t stream) {
  dim3 block(16, 16);
  dim3 grid((ny + block.x - 1) / block.x, (nx + block.y - 1) / block.y);
  CorridorSDFKernel<<<grid, block, 0, stream>>>(
      d_segs, num_segs, d_sdf, nx, ny, x_min, y_min, res, lane_half_width);
}

void LaunchSampleProposals(const float* d_particles, int n_particles,
                           const float* d_priors, int n_priors,
                           float* d_proposals, int n_proposals, int m_global,
                           int dim, float sigma, float global_sigma,
                           uint32_t seed, int iter_idx, cudaStream_t stream) {
  const int total = n_proposals * dim;
  const int block = 256;
  const int grid = (total + block - 1) / block;
  SampleProposalsKernel<<<grid, block, 0, stream>>>(
      d_particles, n_particles, d_priors, n_priors,
      d_proposals, n_proposals, m_global, dim,
      sigma, global_sigma, seed, iter_idx);
}

}  // namespace cuda
}  // namespace otmpc

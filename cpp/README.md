# `libotmpc` — C++17 + CUDA Articulated Truck OT-MPC (SCD)

Standalone, zero-Python-dependency C++17 + CUDA 12 implementation of **OT-MPC (Sinkhorn Coordinate Descent)** for L4 autonomous articulated heavy trucks (`robotruck`, 49t tractor + 13m semi-trailer) and passenger vehicles (`nuPlan` / `NAVSIM`).

Designed as a drop-in, real-time (`2–4 ms`) GPU safety guarantee & post-processing layer replacing iLQR downstream of one-stage Diffusion (`/hirain/planner/trajectories`) and/or two-stage FlowDrive GuardModel (`/hirain/flowdrive/planner/trajectories`), with automatic rule-only fallback when upstream E2E models time out.

## Paper Reference & Attribution (`arXiv:2605.02147v1`)

This module is built inside Vincent Pacelli's upstream `etd` repository and directly implements **Algorithm 2 (Sinkhorn Coordinate Descent, SCD)** from:

> **Sampling-Based Control via Entropy-Regularized Optimal Transport**  
> Vincent Pacelli, Akash Ratheesh, Evangelos A. Theodorou — [arXiv:2605.02147v1](https://arxiv.org/abs/2605.02147) (May 2026)

| Component | Paper (`arXiv:2605.02147v1`) | Our Implementation & L4 Truck Extensions (`v1.1.1-truck-otmpc`) |
|---|---|---|
| **Core Optimizer** | **Algorithm 2 (SCD)**: Eq. 18 local+global mixture proposals, Eq. 13 pure Gibbs target marginal, log-domain Sinkhorn coupling, Eq. 17 barycentric relaxation $z_i \leftarrow (1-\eta)z_i + \eta b_i$ | **1:1 exact implementation** in Python (`src/etd/planning/scd.py`) and single-block shared-memory CUDA (`cpp/cuda/sinkhorn.cu`) |
| **Control Space** | Low-dimensional smooth control parameterization | Clamped uniform cubic **B-spline** (`H=40, K=8`) guaranteeing $C^2$ curvature smoothness |
| **Dynamics & Safety** | General control benchmarks | Extended to **49t articulated truck 7D RK4** (7.5m tractor + 13m semi-trailer), **8-disc exact 2D OBB SDF**, **curved 2D corridor SDF**, `65°` jackknife gate, and `NuPlanPassenger` mode |
| **Global Prior $R_{\text{global}}$** | Generic global prior distribution | Real onboard **one-stage Diffusion / two-stage GuardModel** E2E trajectories + 5 rule-based safety priors + deterministic MRM brake + `agent_prediction_debug` 40-step lookup table |
| **Runtime** | Python / JAX offline evaluation | Zero-Python **C++17 + CUDA 12 GaeaRT node** (`2–4 ms`, >250 Hz), publishing 81-pt ENU `ADCTrajectory` directly to `safety_manager` |

## Milestone Status (`v1.1-truck-otmpc`)

| Track | Status | Verified Result |
|---|---|---|
| **Python v0.9-beta Reference** (`src/etd/planning/`) | Frozen | NAVSIM 77 scenes: PDM **`0.9644`** vs MPPI `0.9059` (`+0.0585`, 43W/11L/23T). HR 72-min KPI hard curves: coll `4.2% → 0.8%`, **13m trailer coll `1.7% → 0.0%`**, `trl_p10 +0.39 m`. |
| **C++17 + CUDA Core** (`cpp/include`, `src`, `cuda`) | Verified | Exact Python↔C++/CUDA parity across 256 real HR KPI trajectories: **`max_rel_cost_err = 1.13e-5`**, **`0/256` safety mismatches**. RTX 3080 Ti latency: **`3.04 ms`** (`128×4`, 329 Hz), **`4.49 ms`** (`512×4`, 223 Hz), NuPlanCar **`1.56 ms`** (642 Hz). |
| **C ABI + Python `ctypes` Bridge** (`c_api.h`, `cpp_solver.py`) | Verified | 120 real HR KPI frames from Python via `libotmpc.so`: **`3.09 ms`** (`P95 3.26 ms`), `mrm=13` (exact match with Python Beta). |
| **GaeaRT Onboard Component** (`cpp/adapters/gaeart/`) | Verified | Built inside `autoe2e:meteor` (CUDA 12.2 static `cudart`), replayed live in `perception-835:closed-loop-pnc-87909` (`mainboard --gpus all`): publishes 81-pt ENU `rina::planning::ADCTrajectory` directly for `safety_manager`. |
| **Neural Agent Prediction Table** (`v1.1`) | Verified | Subscribes `/hirain/planning/agent_prediction_debug` (`track_id` 100% matched, `t=0` anchored, CV fallback). Dense traffic `20261214113400` A/B (164 frames, 8–20 obs): `trl_p10` **`0.53 m → 0.69 m (+30%)`**, `alat_p95` `-11%`, `dk_p95` `-14%`, **`4.14 ms`**. |

## Directory Structure

```text
cpp/
├── CMakeLists.txt
├── include/otmpc/
│   ├── types.hpp            # VehicleParams (Robotruck49t / NuPlanPassenger), FrameInput, PlanResult
│   ├── bspline.hpp          # Clamped uniform cubic B-spline basis & pseudoinverse
│   ├── hitch_observer.hpp   # Innovation-gated RK4 + LiDAR hitch observer (double epoch ts)
│   ├── priors_cpu.hpp       # CPU E2E pure-pursuit + 5 rule priors + MRM + self-OBB filter
│   ├── solver.hpp           # TruckOTMPCSolver (preallocated GPU buffers, zero per-frame malloc)
│   ├── yaml_loader.hpp      # Zero-dependency HR vehicle_param.yaml loader
│   └── c_api.h              # C ABI for Python / nuPlan / PRR ctypes integration
├── src/                     # CPU core & C ABI implementation
├── cuda/
│   ├── corridor_sdf.cu      # GPU 2D curved corridor SDF builder (160x96 @ 0.5m)
│   ├── rollout_eval.cu      # Fused single-kernel 40-step RK4 + 8-disc OBB + pred table + 2D SDF
│   └── sinkhorn.cu          # Single-block shared-memory 30-step log-domain Sinkhorn + barycenter
├── adapters/gaeart/
│   ├── oTMPC component      # otmpc_component.{h,cpp} (ENU ADCTrajectory + per-frame CSV diag)
│   ├── conf/                # robotruck_vehicle_param.yaml, main & redundancy gflags
│   ├── dag/                 # single-channel & dual-channel isolated DAG templates
│   └── scripts/             # build_in_docker.sh & run_replay_docker.sh
└── tests/
    ├── test_parity.cpp      # Golden Python <-> C++/CUDA parity + dual vehicle mode tests
    └── bench_kpi.cpp        # End-to-end GPU latency benchmark
```

## Quick Commands (Ubuntu Host)

```bash
# 1. Host standalone build + parity test + latency benchmark
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build cpp/build -j
./cpp/build/test_parity results/cpp_parity_golden.bin
./cpp/build/bench_kpi

# 2. Vehicle Docker build (autoe2e:meteor + RINA SDK)
bash cpp/adapters/gaeart/scripts/build_in_docker.sh

# 3. Live GaeaRT mainboard replay on real HR KPI .ad.record (0=neural pred, 1=CV only)
bash cpp/adapters/gaeart/scripts/run_replay_docker.sh \
  /data/datasets/AD_Datasets/HR/truck_20261214/20261214113400/ad.record 20 0
```

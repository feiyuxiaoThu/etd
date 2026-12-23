#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
REPO_DIR="$(cd "$CPP_DIR/.." && pwd)"
BUILD_IMAGE="${BUILD_IMAGE:-autoe2e:meteor}"
RUNTIME_IMAGE="${RUNTIME_IMAGE:-perception-835:closed-loop-pnc-87909}"
RINA_HOST_DIR="${RINA_HOST_DIR:-/home/xfyai/workspace/e2e/flowdrive_guard_sm86/cpp_node}"
DEPS_CACHE="$CPP_DIR/.docker_deps"

# 1. Extract /opt/gaea/deps headers & libs once from runtime image
if [[ ! -d "$DEPS_CACHE/gaea_deps/include" ]]; then
  echo "[1/2] Extracting /opt/gaea/deps from $RUNTIME_IMAGE ..."
  mkdir -p "$DEPS_CACHE/gaea_deps"
  docker run --rm --entrypoint /bin/bash \
    -v "$DEPS_CACHE:/out" \
    "$RUNTIME_IMAGE" -c "
      cp -a /opt/gaea/deps/include /out/gaea_deps/
      cp -a /opt/gaea/deps/lib /out/gaea_deps/
    "
fi

# 2. Build libotmpc.so + libotmpc_gaeart_component.so inside Ubuntu 22.04 (GLIBC 2.35) + CUDA 12.2
echo "[2/2] Building libotmpc + libotmpc_gaeart_component inside $BUILD_IMAGE ..."
docker run --rm --entrypoint /bin/bash \
  -v "$REPO_DIR:/workspace/etd" \
  -v "$RINA_HOST_DIR:/rina:ro" \
  "$BUILD_IMAGE" -c "
    set -euo pipefail
    mkdir -p /workspace/etd/cpp/build_docker
    cd /workspace/etd/cpp/build_docker
    cmake .. \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DRINA_ROOT=/rina \
      -DGAEA_DEPS_ROOT=/workspace/etd/cpp/.docker_deps/gaea_deps \
      -DOTMPC_BUILD_GAEART_COMPONENT=ON \
      -DOTMPC_BUILD_TESTS=ON
    make -j\$(nproc)
    ls -lh libotmpc.so libotmpc_gaeart_component.so
  "

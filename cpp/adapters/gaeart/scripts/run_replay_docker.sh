#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
REPO_DIR="$(cd "$CPP_DIR/.." && pwd)"
RUNTIME_IMAGE="${RUNTIME_IMAGE:-perception-835:closed-loop-pnc-87909}"
RINA_HOST_DIR="${RINA_HOST_DIR:-/home/xfyai/workspace/e2e/flowdrive_guard_sm86/cpp_node}"
RECORD_PATH="${1:-/data/datasets/AD_Datasets/HR/truck_20261214/20261214113000/ad.record}"
DURATION_SEC="${2:-20}"
DISABLE_PRED="${3:-0}"
OUT_DIR="$CPP_DIR/replay_out"

if [[ ! -f "$CPP_DIR/build_docker/libotmpc_gaeart_component.so" ]]; then
  echo "libotmpc_gaeart_component.so not found. Run build_in_docker.sh first." >&2
  exit 1
fi
if [[ ! -f "$RECORD_PATH" ]]; then
  echo "Record file not found: $RECORD_PATH" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/otmpc_out.record* "$OUT_DIR"/mainboard.log "$OUT_DIR"/rec.log "$OUT_DIR"/play.log
REC_DIR="$(cd "$(dirname "$RECORD_PATH")" && pwd)"
REC_BASE="$(basename "$RECORD_PATH")"

docker run --rm --gpus all --ipc=private --shm-size=2g --entrypoint /bin/bash \
  -v "$RINA_HOST_DIR:/rina:ro" \
  -v "$REPO_DIR:/workspace/etd" \
  -v "$REC_DIR:/records:ro" \
  -v "$OUT_DIR:/replay_out" \
  "$RUNTIME_IMAGE" -c "
    set -eo pipefail
    source /rina/gaea.bash || true
    export LD_LIBRARY_PATH=/workspace/etd/cpp/build_docker:/rina/lib:/opt/gaea/deps/lib:/usr/local/cuda-12.1/lib64:\${LD_LIBRARY_PATH:-}
    export OTMPC_DISABLE_AGENT_PRED="$DISABLE_PRED"
    mainboard -d /workspace/etd/cpp/adapters/gaeart/dag/otmpc_truck_planner.dag > /replay_out/mainboard.log 2>&1 &
    MB_PID=\$!
    sleep 3
    gaea_recorder record -c /hirain/otmpc/planning/trajectory -c /hirain/otmpc/planner/trajectories -o /replay_out/otmpc_out.record > /replay_out/rec.log 2>&1 &
    REC_PID=\$!
    sleep 1
    gaea_recorder play -f /records/$REC_BASE -t $DURATION_SEC > /dev/null 2>&1 || true
    sleep 1
    kill -INT \$REC_PID \$MB_PID 2>/dev/null || true
    wait \$REC_PID 2>/dev/null || true
    wait \$MB_PID 2>/dev/null || true
    ls -lh /replay_out
    echo '=== MAINBOARD LOG (OTMPCComponent) ==='
    grep -E 'OTMPCComponent|ERROR|FATAL' /replay_out/mainboard.log | head -n 30 || true
  "

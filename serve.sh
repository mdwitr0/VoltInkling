#!/usr/bin/env bash
set -euo pipefail

# VoltInkling launcher (thin wrapper over voltinkling-sm86:latest entrypoint)
# Usage:
#   ./serve.sh                              # TP=2, 200k context, DSpark k=7 greedy, port 5840
#   MAX_LEN=124000 MAX_SEQS=2 ./serve.sh    # TP=2, 2 concurrent streams
#   MODE=tp1 GPU=0 MAX_LEN=3072 ./serve.sh  # single GPU test
#   ./serve.sh stop

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/.env"
  set +a
fi

IMAGE="${IMAGE:-voltinkling-sm86:latest}"
MODEL_DIR="${MODEL_DIR:-${HOME}/models/Inkling-2-Mini}"
CACHE_DIR="${CACHE_DIR:-${HOME}/.cache}"
MODE="${MODE:-tp2}"
GPU="${GPU:-0}"
PORT="${PORT:-5840}"
CPUSET="${CPUSET:-}"

if [[ "${1:-}" == "stop" ]]; then
  docker rm -f voltinkling-tp2 voltinkling-tp1 voltinkling-dp0 voltinkling-dp1 2>/dev/null || true
  echo "Stopped VoltInkling containers."
  exit 0
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "ERROR: MODEL_DIR does not exist: $MODEL_DIR" >&2
  echo "Download weights first: huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir \"$MODEL_DIR\"" >&2
  exit 1
fi

run_container() {
  local name="$1" gpus="$2" cpuset="$3" tp="$4" max_len="$5" port="$6"
  docker rm -f "$name" >/dev/null 2>&1 || true

  local cpu_args=()
  [[ -n "$cpuset" ]] && cpu_args=(--cpuset-cpus="$cpuset")

  local pcie_ipc="${PCIE_IPC:-1}"
  [[ "$tp" -le 1 ]] && pcie_ipc="0"

  echo "Starting $name (mode=$MODE, tp=$tp, max_len=$max_len, port=$port)..."
  docker run -d \
    --name "$name" \
    --restart unless-stopped \
    --gpus "$gpus" \
    "${cpu_args[@]}" \
    --ipc=host \
    --network host \
    --init \
    --ulimit memlock=-1:-1 \
    -e VLLM_NO_USAGE_STATS=1 \
    -e DO_NOT_TRACK=1 \
    -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
    -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="$pcie_ipc" \
    -e TP_SIZE="$tp" \
    -e MAX_LEN="$max_len" \
    -e MAX_SEQS="${MAX_SEQS:-1}" \
    -e GPU_UTIL="${GPU_UTIL:-0.98}" \
    -e KV_DTYPE="${KV_DTYPE:-bfloat16}" \
    -e SPEC_K="${SPEC_K:-7}" \
    -e DRAFT_METHOD="${DRAFT_METHOD:-greedy}" \
    -e LANG_ONLY="${LANG_ONLY:-1}" \
    -e BIND="${BIND:-127.0.0.1}" \
    -e PORT="$port" \
    -e VLLM_API_KEY="${VLLM_API_KEY:-}" \
    -e EXTRA_ARGS="${EXTRA_ARGS:-}" \
    -v "${MODEL_DIR}:/model:ro" \
    -v "${CACHE_DIR}/vllm:/root/.cache/vllm" \
    -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer" \
    -v "${CACHE_DIR}/humming:/root/.cache/humming" \
    "$IMAGE" >/dev/null
}

mkdir -p "${CACHE_DIR}/vllm" "${CACHE_DIR}/flashinfer" "${CACHE_DIR}/humming"

case "$MODE" in
  tp2)
    run_container "voltinkling-tp2" "all" "$CPUSET" 2 "${MAX_LEN:-458752}" "$PORT"
    ;;
  tp1)
    GPU_UTIL="${GPU_UTIL:-0.96}" run_container "voltinkling-tp1" "\"device=${GPU}\"" "$CPUSET" 1 "${MAX_LEN:-3072}" "$PORT"
    ;;
  dp2)
    GPU_UTIL="${GPU_UTIL:-0.96}" run_container "voltinkling-dp0" '"device=0"' "0-5" 1 "${MAX_LEN:-3072}" "$PORT"
    GPU_UTIL="${GPU_UTIL:-0.96}" run_container "voltinkling-dp1" '"device=1"' "6-11" 1 "${MAX_LEN:-3072}" "$((PORT + 1))"
    ;;
  *)
    echo "Unknown MODE=$MODE (use tp2, tp1, or dp2)" >&2
    exit 1
    ;;
esac

echo "Container started. Follow logs with: docker logs -f voltinkling-${MODE/dp2/dp0}"

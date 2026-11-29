#!/usr/bin/env bash
set -euo pipefail

# VoltInkling launcher for Thinking Machines Inkling-2-Mini on RTX 3090 (Ampere sm_86)
# Usage:
#   ./serve.sh                       # TP=2, 200k context, DSpark k=7 greedy, PCIe IPC, port 5840
#   MAX_LEN=124000 MAX_SEQS=2 ./serve.sh
#   MODE=tp1 GPU=0 MAX_LEN=3072 ./serve.sh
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
MODE="${MODE:-tp2}"                  # tp2 | tp1 | dp2
GPU="${GPU:-0}"                      # used for tp1
PORT="${PORT:-5840}"
SPEC_K="${SPEC_K:-7}"                # 0 disables DSpark; 7 matches checkpoint draft_block_size-1
DRAFT_METHOD="${DRAFT_METHOD:-greedy}" # greedy (fused TP-aware argmax) | probabilistic
LANG_ONLY="${LANG_ONLY:-1}"          # 1 = --language-model-only (saves ~1GB VRAM for KV cache)
KV_DTYPE="${KV_DTYPE:-bfloat16}"     # bfloat16 on sm_86
QUANT="${QUANT:-auto}"               # auto lets Inkling2QuantConfig load hf_quant_config.json
GPU_UTIL="${GPU_UTIL:-0.98}"
MAX_SEQS="${MAX_SEQS:-1}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
CPUSET="${CPUSET:-}"                 # optional e.g. "0-5" for single CCD on Ryzen
PCIE_IPC="${PCIE_IPC:-1}"            # 1 = VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
CACHE_DIR="${CACHE_DIR:-${HOME}/.cache}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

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

build_vllm_args() {
  local tp="$1"
  local max_len="$2"
  local port="$3"
  local args=(
    /model
    --served-model-name inkling-2-mini
    --trust-remote-code
    --tensor-parallel-size "$tp"
    --block-size 16
    --kv-cache-dtype "$KV_DTYPE"
    --gpu-memory-utilization "$GPU_UTIL"
    --max-model-len "$max_len"
    --max-num-batched-tokens "$MAX_BATCHED"
    --max-num-seqs "$MAX_SEQS"
    --cudagraph-capture-sizes 1 2 4 8 16
    --async-scheduling
    --enable-prefix-caching
    --disable-custom-all-reduce
    --compilation-config '{"custom_ops":["none"]}'
    --kernel-config '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"],"rotary_embedding":["native"],"rotary_embedding_query_only":["native"]}}'
    --reasoning-parser inkling
    --tool-call-parser inkling
    --enable-auto-tool-choice
    --host 0.0.0.0
    --port "$port"
  )
  if [[ "$QUANT" != "auto" && -n "$QUANT" ]]; then
    args+=(--quantization "$QUANT")
  fi
  if [[ "$LANG_ONLY" == "1" ]]; then
    args+=(--language-model-only)
  fi
  if [[ "$SPEC_K" != "0" ]]; then
    args+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${SPEC_K},\"draft_sample_method\":\"${DRAFT_METHOD}\"}")
  fi
  # shellcheck disable=SC2206
  if [[ -n "$EXTRA_ARGS" ]]; then
    args+=($EXTRA_ARGS)
  fi
  printf '%s\0' "${args[@]}"
}

run_container() {
  local name="$1"
  local gpus="$2"
  local cpuset="$3"
  local tp="$4"
  local max_len="$5"
  local port="$6"

  docker rm -f "$name" >/dev/null 2>&1 || true

  local env_args=(
    -e VLLM_NO_USAGE_STATS=1
    -e DO_NOT_TRACK=1
    -e CUDA_DEVICE_MAX_CONNECTIONS=1
  )
  if [[ "$tp" -gt 1 && "$PCIE_IPC" == "1" ]]; then
    env_args+=(-e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1)
  fi

  local cpu_args=()
  if [[ -n "$cpuset" ]]; then
    cpu_args=(--cpuset-cpus="$cpuset")
  fi

  local vllm_args=()
  while IFS= read -r -d '' item; do
    vllm_args+=("$item")
  done < <(build_vllm_args "$tp" "$max_len" "$port")

  echo "Starting $name (mode=$MODE, gpus=$gpus, tp=$tp, max_len=$max_len, spec_k=$SPEC_K, draft=$DRAFT_METHOD, port=$port)..."
  docker run -d \
    --name "$name" \
    --restart unless-stopped \
    --gpus "$gpus" \
    "${cpu_args[@]}" \
    --ipc=host \
    --network host \
    --init \
    --ulimit memlock=-1:-1 \
    "${env_args[@]}" \
    -v "${MODEL_DIR}:/model:ro" \
    -v "${CACHE_DIR}/vllm:/root/.cache/vllm" \
    -v "${CACHE_DIR}/flashinfer:/root/.cache/flashinfer" \
    -v "${CACHE_DIR}/humming:/root/.cache/humming" \
    "$IMAGE" \
    "${vllm_args[@]}" >/dev/null
}

mkdir -p "${CACHE_DIR}/vllm" "${CACHE_DIR}/flashinfer" "${CACHE_DIR}/humming"

case "$MODE" in
  tp2)
    MAX_LEN="${MAX_LEN:-204800}"
    run_container "voltinkling-tp2" "all" "$CPUSET" 2 "$MAX_LEN" "$PORT"
    ;;
  tp1)
    MAX_LEN="${MAX_LEN:-3072}"
    GPU_UTIL="${GPU_UTIL:-0.96}"
    run_container "voltinkling-tp1" "\"device=${GPU}\"" "$CPUSET" 1 "$MAX_LEN" "$PORT"
    ;;
  dp2)
    MAX_LEN="${MAX_LEN:-3072}"
    GPU_UTIL="${GPU_UTIL:-0.96}"
    run_container "voltinkling-dp0" '"device=0"' "$CPUSET" 1 "$MAX_LEN" "$PORT"
    run_container "voltinkling-dp1" '"device=1"' "$CPUSET" 1 "$MAX_LEN" "$((PORT + 1))"
    ;;
  *)
    echo "Unknown MODE=$MODE (use tp2, tp1, or dp2)" >&2
    exit 1
    ;;
esac

echo "Container started. Follow logs with: docker logs -f voltinkling-${MODE/dp2/dp0}"

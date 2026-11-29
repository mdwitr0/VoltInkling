#!/usr/bin/env bash
set -euo pipefail

# If custom args are passed explicitly, forward them directly to vllm serve.
if [[ "$#" -gt 0 ]]; then
  exec vllm serve "$@"
fi

TP_SIZE="${TP_SIZE:-2}"
MAX_LEN="${MAX_LEN:-204800}"
MAX_SEQS="${MAX_SEQS:-1}"
GPU_UTIL="${GPU_UTIL:-0.98}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
KV_DTYPE="${KV_DTYPE:-bfloat16}"
SPEC_K="${SPEC_K:-7}"
DRAFT_METHOD="${DRAFT_METHOD:-greedy}"
LANG_ONLY="${LANG_ONLY:-1}"
BIND="${BIND:-127.0.0.1}"
PORT="${PORT:-5840}"
VLLM_API_KEY="${VLLM_API_KEY:-}"
SERVED_NAME="${SERVED_NAME:-inkling-2-mini}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

args=(
  /model
  --served-model-name "$SERVED_NAME"
  --trust-remote-code
  --tensor-parallel-size "$TP_SIZE"
  --block-size 16
  --kv-cache-dtype "$KV_DTYPE"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MAX_LEN"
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
  --host "$BIND"
  --port "$PORT"
)

if [[ -n "$VLLM_API_KEY" ]]; then
  args+=(--api-key "$VLLM_API_KEY")
fi

if [[ "$LANG_ONLY" == "1" ]]; then
  args+=(--language-model-only)
fi

if [[ "$SPEC_K" != "0" ]]; then
  args+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${SPEC_K},\"draft_sample_method\":\"${DRAFT_METHOD}\"}")
fi

if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  args+=($EXTRA_ARGS)
fi

exec vllm serve "${args[@]}"

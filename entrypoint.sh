#!/usr/bin/env bash
set -euo pipefail

# If custom args are passed explicitly, forward them directly to vllm serve.
if [[ "$#" -gt 0 ]]; then
  exec vllm serve "$@"
fi

TP_SIZE="${TP_SIZE:-2}"
MAX_LEN="${MAX_LEN:-262144}"
MAX_SEQS="${MAX_SEQS:-1}"
GPU_UTIL="${GPU_UTIL:-0.98}"
MAX_BATCHED="${MAX_BATCHED:-4096}"
KV_DTYPE="${KV_DTYPE:-bfloat16}"
SPEC_K="${SPEC_K:-7}"
DRAFT_METHOD="${DRAFT_METHOD:-greedy}"
SPEC_SCHED="${SPEC_SCHED:-[[1,1,7],[2,2,4],[3,4,2],[5,256,1]]}"
LANG_ONLY="${LANG_ONLY:-1}"
ASYNC_SCHED="${ASYNC_SCHED:-1}"
export VLLM_SCONV_TAIL="${VLLM_SCONV_TAIL:-1}"
export INKLING2_FAR_ATTN="${INKLING2_FAR_ATTN:-1}"
export VLLM_ATTN_SM86_TUNE="${VLLM_ATTN_SM86_TUNE:-1}"
export VLLM_ATTN_SPLITK="${VLLM_ATTN_SPLITK:-5}"
export VLLM_ATTN_RES_2PASS="${VLLM_ATTN_RES_2PASS:-1}"
export VLLM_DECODE_SPLIT_MULT="${VLLM_DECODE_SPLIT_MULT:-2}"
export VLLM_USE_BREAKABLE_CUDAGRAPH="${VLLM_USE_BREAKABLE_CUDAGRAPH:-0}"
if [[ "$TP_SIZE" == "2" && -z "${VLLM_HUMMING_SM86_TUNE+x}" ]]; then
  export VLLM_HUMMING_SM86_TUNE="/etc/voltinkling/humming_v3_tp2_sm86_unlocked.json"
fi
PREFIX_RET="${PREFIX_RET:-$(case "$KV_DTYPE" in fp8*) echo 128;; *) echo 64;; esac)}"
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
  --kv-cache-dtype "$KV_DTYPE"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MAX_LEN"
  --max-num-batched-tokens "$MAX_BATCHED"
  --max-num-seqs "$MAX_SEQS"
  --cudagraph-capture-sizes 1 2 4 8 16
  --enable-prefix-caching
  --prefix-cache-retention-interval "$PREFIX_RET"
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

if [[ "$ASYNC_SCHED" == "1" ]]; then
  args+=(--async-scheduling)
else
  args+=(--no-async-scheduling)
fi

if [[ "$LANG_ONLY" == "1" ]]; then
  args+=(--language-model-only)
fi

if [[ "$SPEC_K" != "0" ]]; then
  if [[ -n "$SPEC_SCHED" ]]; then
    args+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${SPEC_K},\"draft_sample_method\":\"${DRAFT_METHOD}\",\"num_speculative_tokens_per_batch_size\":${SPEC_SCHED}}")
  else
    args+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${SPEC_K},\"draft_sample_method\":\"${DRAFT_METHOD}\"}")
  fi
fi

if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  args+=($EXTRA_ARGS)
fi

exec vllm serve "${args[@]}"

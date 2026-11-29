#!/usr/bin/env bash
set -euo pipefail

# RTX 3090 hardware tuning for memory-bandwidth-bound LLM decode.
# Prevents P8 (210 MHz) drops between DSpark verify bursts while keeping thermals safe.
# Usage:
#   sudo ./gpu-tune.sh apply
#   sudo POWER_LIMIT=350 CLOCK_RANGE=1750,1920 ./gpu-tune.sh apply
#   sudo ./gpu-tune.sh reset

ACTION="${1:-apply}"
GPUS="${GPUS:-0,1}"
POWER_LIMIT="${POWER_LIMIT:-300}"
CLOCK_RANGE="${CLOCK_RANGE:-1500,1800}"

case "$ACTION" in
  apply)
    nvidia-smi -pm 1
    nvidia-smi -i "$GPUS" -pl "$POWER_LIMIT"
    nvidia-smi -i "$GPUS" -lgc "$CLOCK_RANGE"
    echo "Applied: persistence mode ON, power limit ${POWER_LIMIT} W, graphics clock ${CLOCK_RANGE} MHz on GPU ${GPUS}."
    nvidia-smi --query-gpu=index,name,pstate,clocks.gr,clocks.mem,power.limit --format=csv
    ;;
  reset)
    nvidia-smi -i "$GPUS" -rgc
    nvidia-smi -i "$GPUS" -pl 300
    echo "Reset graphics clock locks and restored 300 W power limit on GPU ${GPUS}."
    nvidia-smi --query-gpu=index,name,pstate,clocks.gr,clocks.mem,power.limit --format=csv
    ;;
  *)
    echo "Usage: sudo $0 [apply|reset]" >&2
    exit 1
    ;;
esac

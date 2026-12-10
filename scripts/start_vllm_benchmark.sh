#!/usr/bin/env bash

set -euo pipefail

VLLM_BIN="${VLLM_BIN:-/home/aida/vllm/.venv/bin/vllm}"
MODEL_DIR="${MODEL_DIR:-/home/aida/vllm/Qwen3-4B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-4b}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
OPTIMIZATION_LEVEL="${OPTIMIZATION_LEVEL:-0}"
PREFIX_CACHING="${PREFIX_CACHING:-enabled}"

case "${OPTIMIZATION_LEVEL}" in
  0|2) ;;
  *)
    echo "OPTIMIZATION_LEVEL must be 0 or 2" >&2
    exit 2
    ;;
esac

case "${PREFIX_CACHING}" in
  enabled) PREFIX_CACHING_FLAG="--enable-prefix-caching" ;;
  disabled) PREFIX_CACHING_FLAG="--disable-prefix-caching" ;;
  *)
    echo "PREFIX_CACHING must be enabled or disabled" >&2
    exit 2
    ;;
esac

export VLLM_USE_FLASHINFER_SAMPLER=0

exec "${VLLM_BIN}" serve "${MODEL_DIR}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${VLLM_HOST}" \
  --port "${VLLM_PORT}" \
  --dtype half \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.75 \
  --optimization-level "${OPTIMIZATION_LEVEL}" \
  "${PREFIX_CACHING_FLAG}"

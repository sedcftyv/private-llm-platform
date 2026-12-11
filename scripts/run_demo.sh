#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(dirname -- "${SCRIPT_DIR}")}"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_DIR}/.venv/bin/python}"
ARTIFACT_DIR="${DEMO_ARTIFACT_DIR:-${PROJECT_DIR}/artifacts/day14}"
VLLM_HEALTH_URL="${VLLM_HEALTH_URL:-http://127.0.0.1:8000/health}"
GATEWAY_HEALTH_URL="${GATEWAY_HEALTH_URL:-http://127.0.0.1:8080/health}"
GATEWAY_READY_URL="${GATEWAY_READY_URL:-http://127.0.0.1:8080/ready}"
GATEWAY_BASE_URL="${GATEWAY_BASE_URL:-http://127.0.0.1:8080}"
DEMO_REUSE_SERVICES="${DEMO_REUSE_SERVICES:-0}"

vllm_pid=""
gateway_pid=""
vllm_owned="false"
gateway_owned="false"

stop_group() {
  local pid="$1"
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    return
  fi
  kill -INT -- "-${pid}" 2>/dev/null || true
  for _ in {1..30}; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      return
    fi
    sleep 1
  done
  kill -TERM -- "-${pid}" 2>/dev/null || true
}

cleanup() {
  if [[ "${gateway_owned}" == "true" ]]; then
    stop_group "${gateway_pid}"
  fi
  if [[ "${vllm_owned}" == "true" ]]; then
    stop_group "${vllm_pid}"
  fi
}

wait_for_url() {
  local name="$1"
  local url="$2"
  local timeout_seconds="$3"
  local pid="$4"
  local started
  started="$(date +%s)"
  while true; do
    if curl --noproxy '*' --fail --silent --show-error --max-time 2 \
      "${url}" >/dev/null 2>&1; then
      return
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "${name} exited before becoming ready" >&2
      return 1
    fi
    if (( $(date +%s) - started >= timeout_seconds )); then
      echo "Timed out waiting for ${name}: ${url}" >&2
      return 1
    fi
    sleep 1
  done
}

ensure_url_unused() {
  local name="$1"
  local url="$2"
  if curl --noproxy '*' --silent --max-time 2 "${url}" >/dev/null 2>&1; then
    echo "${name} is already running at ${url}; stop it before running the demo" >&2
    exit 2
  fi
}

url_is_healthy() {
  curl --noproxy '*' --fail --silent --show-error --max-time 2 \
    "$1" >/dev/null 2>&1
}

trap cleanup EXIT INT TERM
cd "${PROJECT_DIR}"
mkdir -p "${ARTIFACT_DIR}/logs"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="${NO_PROXY}"

echo "[setup] building the deterministic knowledge index"
"${PYTHON_BIN}" scripts/build_knowledge_base.py documents \
  --output data/knowledge_base >/dev/null

if url_is_healthy "${VLLM_HEALTH_URL}"; then
  if [[ "${DEMO_REUSE_SERVICES}" != "1" ]]; then
    ensure_url_unused "vLLM" "${VLLM_HEALTH_URL}"
  fi
  echo "[setup] reusing the healthy vLLM service"
else
  ensure_url_unused "vLLM" "${VLLM_HEALTH_URL}"
  echo "[setup] starting vLLM"
  setsid scripts/start_vllm_o0.sh >"${ARTIFACT_DIR}/logs/vllm.log" 2>&1 &
  vllm_pid="$!"
  vllm_owned="true"
  wait_for_url "vLLM" "${VLLM_HEALTH_URL}" 600 "${vllm_pid}"
fi

if url_is_healthy "${GATEWAY_HEALTH_URL}"; then
  if [[ "${DEMO_REUSE_SERVICES}" != "1" ]]; then
    ensure_url_unused "gateway" "${GATEWAY_HEALTH_URL}"
  fi
  echo "[setup] reusing the healthy model gateway"
else
  ensure_url_unused "gateway" "${GATEWAY_HEALTH_URL}"
  echo "[setup] starting the model gateway"
  setsid scripts/start_gateway.sh >"${ARTIFACT_DIR}/logs/gateway.log" 2>&1 &
  gateway_pid="$!"
  gateway_owned="true"
  wait_for_url "gateway" "${GATEWAY_READY_URL}" 180 "${gateway_pid}"
fi

echo "[demo] running live and offline evidence checks"
"${PYTHON_BIN}" scripts/demo.py \
  --base-url "${GATEWAY_BASE_URL}" \
  --output "${ARTIFACT_DIR}/demo-output.json" \
  "$@"

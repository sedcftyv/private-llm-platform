#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(dirname -- "${SCRIPT_DIR}")}"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_DIR}/.venv/bin/python}"
GATEWAY_HOST="${GATEWAY_HOST:-127.0.0.1}"
GATEWAY_PORT="${GATEWAY_PORT:-8080}"

cd "${PROJECT_DIR}"

exec "${PYTHON_BIN}" -m uvicorn private_llm_platform.gateway.app:app \
  --app-dir "${PROJECT_DIR}/src" \
  --host "${GATEWAY_HOST}" \
  --port "${GATEWAY_PORT}"

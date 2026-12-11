#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname -- "${SCRIPT_DIR}")"
REPRO_ROOT="$(mktemp -d /tmp/private-llm-platform-repro.XXXXXX)"
SOURCE_DIR="${REPRO_ROOT}/source"
VENV_DIR="${REPRO_ROOT}/venv"

cleanup() {
  if [[ "${KEEP_REPRO_DIR:-0}" == "1" ]]; then
    echo "Clean reproduction directory retained at ${REPRO_ROOT}"
  else
    if [[ "${REPRO_ROOT}" != /tmp/private-llm-platform-repro.* ]]; then
      echo "Refusing to remove unexpected path: ${REPRO_ROOT}" >&2
      return 1
    fi
    rm -rf -- "${REPRO_ROOT}"
  fi
}

trap cleanup EXIT INT TERM
mkdir -p "${SOURCE_DIR}"
cd "${PROJECT_DIR}"

echo "[1/5] creating a clean source snapshot"
git ls-files --cached --others --exclude-standard -z \
  | tar --null --files-from=- --create --file=- \
  | tar --extract --file=- --directory="${SOURCE_DIR}"

echo "[2/5] creating a new Python 3.12 virtual environment"
uv venv --python 3.12 "${VENV_DIR}"

echo "[3/5] installing exactly from uv.lock"
cd "${SOURCE_DIR}"
VIRTUAL_ENV="${VENV_DIR}" uv sync --active --frozen --dev

echo "[4/5] running lint and tests outside the project .venv"
"${VENV_DIR}/bin/python" -m ruff check .
"${VENV_DIR}/bin/python" -m pytest -q

echo "[5/5] auditing versioned evidence and documented claims"
"${VENV_DIR}/bin/python" scripts/audit_project.py \
  --output "${REPRO_ROOT}/clean-audit.json" >/dev/null

echo "Clean reproduction PASS"
echo "Python: $("${VENV_DIR}/bin/python" --version)"
echo "Environment: ${VENV_DIR}"

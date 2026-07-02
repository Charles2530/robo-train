#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${PROJECT_ROOT}/scripts/frameworks/kai0/_bootstrap.sh"
PYTHON_BIN="$(resolve_project_python "${PROJECT_ROOT}" "${KAI0_BOOTSTRAP_CONFIG:-${PROJECT_ROOT}/configs/frameworks/kai0/base/kai0_jax.yaml}")"
export_robo_train_pythonpath "$PROJECT_ROOT"

EXTRA_ARGS=()
if [[ $# -gt 0 && "$1" != --* ]]; then
  EXTRA_ARGS+=(--backend-option "encode_variant=$1")
  shift
fi

cd "$PROJECT_ROOT"
exec "$PYTHON_BIN" -m robo_train.cli.train --framework kai0 pi05_arrange_flowers_encode "${EXTRA_ARGS[@]}" "$@"

#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export NUM_WORKERS="${NUM_WORKERS:-2}"
export NUM_TRAIN_STEPS="${NUM_TRAIN_STEPS:-10000}"
export LOG_INTERVAL="${LOG_INTERVAL:-100}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
export KEEP_PERIOD="${KEEP_PERIOD:-5000}"
export RUN_NAME="${RUN_NAME:-run1-put-books-back-table30v2-joint-10000step-1card-bs${BATCH_SIZE}}"

if [[ "${KAI0_TORCH_COMPAT:-0}" == "1" ]]; then
  exec bash "${PROJECT_ROOT}/scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh" "$@"
fi

OPENPI_PYTHON="${KAI0_OPENPI_PYTHON:-}"
if [[ -z "${OPENPI_PYTHON}" && -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  OPENPI_PYTHON="${PROJECT_ROOT}/.venv/bin/python"
fi
if [[ -z "${OPENPI_PYTHON}" ]]; then
  OPENPI_PYTHON="python"
fi

if ! "${OPENPI_PYTHON}" - <<'PY' >/dev/null 2>&1
import jax
import flax.nnx  # noqa: F401
import optax  # noqa: F401
assert any(device.platform == "gpu" for device in jax.devices()), jax.devices()
PY
then
  cat >&2 <<EOF
${OPENPI_PYTHON} cannot run the exact OpenPI/JAX GPU trainer.
Set KAI0_OPENPI_PYTHON to a Python environment with jax[cuda12]==0.5.3, flax==0.10.2, optax, tyro, and wandb.
EOF
  exit 2
fi

export KAI0_ROOT="${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
export OPENPI_SAVE_PARAMS_ONLY="${OPENPI_SAVE_PARAMS_ONLY:-1}"

DATA_REPO="${KAI0_DATA_REPO:-${PROJECT_ROOT}/datasets/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back}"
WEIGHT_PARAMS="${KAI0_WEIGHT_PARAMS:-${PROJECT_ROOT}/checkpoints/kai0/kai0-base/pi05_base/params}"
CHECKPOINT_BASE_DIR="${KAI0_CHECKPOINT_BASE_DIR:-checkpoints/openpi_jax}"

exec "${OPENPI_PYTHON}" "${PROJECT_ROOT}/scripts/openpi_train.py" \
  pi05_put_the_books_back_table30v2_joint \
  --exp-name "${RUN_NAME}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-train-steps "${NUM_TRAIN_STEPS}" \
  --log-interval "${LOG_INTERVAL}" \
  --save-interval "${SAVE_INTERVAL}" \
  --keep-period "${KEEP_PERIOD}" \
  --checkpoint-base-dir "${CHECKPOINT_BASE_DIR}" \
  --data.repo-id "${DATA_REPO}" \
  --weight-loader.params-path "${WEIGHT_PARAMS}" \
  --overwrite \
  "$@"

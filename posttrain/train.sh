#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

exec "${POSTTRAIN_PYTHON:-python}" -m torch.distributed.run \
  --standalone --nproc-per-node "${POSTTRAIN_NPROC:-8}" \
  --module lerobot.scripts.sagevla_d0_train "$@"

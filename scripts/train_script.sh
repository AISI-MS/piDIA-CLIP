#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" "$SCRIPT_DIR/train_script.py" --config "${1:-$SCRIPT_DIR/../configs/train.yaml}"

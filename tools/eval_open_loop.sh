#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -lt 2 || "${1:-}" == --help ]]; then
  echo "Usage: tools/eval_open_loop.sh CHECKPOINT OUTPUT_DIR [--config CONFIG] [test.py options]"
  [[ "${1:-}" == --help ]] && exit 0
  exit 2
fi
checkpoint=$1
output=$2
shift 2
config=adzoo/aurora/configs_V2Xbench/aurora_stage3_fused_eval.py
planning=(--require-planning)
if [[ "${1:-}" == --config ]]; then
  config=${2:?Missing config path}
  shift 2
  planning=()
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC:-8}" \
  adzoo/aurora/test.py "$config" "$checkpoint" --launcher pytorch --output-dir "$output" \
  "${planning[@]}" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -lt 1 || "${1:-}" == --help ]]; then
  echo "Usage: tools/train_stage.sh {1_1|1_2|1_3|2|3} [train.py options]"
  exit "$(( $# == 0 ))"
fi
stage=$1
shift
case "$stage" in 1_1|1_2|1_3|2|3) ;; *) echo "Unknown stage: $stage" >&2; exit 2;; esac
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC:-8}" \
  adzoo/aurora/train.py "adzoo/aurora/configs_V2Xbench/aurora_stage${stage}_train.py" \
  --work-dir "adzoo/aurora/work_dirs_V2Xbench/aurora_stage${stage}_train" \
  --launcher pytorch --seed 0 --deterministic --no-validate "$@"

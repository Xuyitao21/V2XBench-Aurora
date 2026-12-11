#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ "${1:-}" == --help ]]; then
  echo "Usage: CARLA_ROOT=/path/to/CARLA leaderboard_eval/scripts/run_custom50.sh CHECKPOINT OUTPUT_DIR [--routes-subset 0] [--resume]"
  exit 0
fi
checkpoint=${1:?Missing checkpoint path}
run=${2:?Missing output directory}
shift 2
: "${CARLA_ROOT:?Set CARLA_ROOT to the CARLA 0.9.15 installation with Town12}"
CARLA_ROOT=$(realpath "$CARLA_ROOT")
export CARLA_ROOT
[[ -x "$CARLA_ROOT/CarlaUE4.sh" ]] || { echo "CarlaUE4.sh not found in CARLA_ROOT" >&2; exit 2; }
[[ -s "$checkpoint" && -d ckpts/pretrain_qformer ]] || {
  echo "The final checkpoint and ckpts/pretrain_qformer/ must be supplied externally." >&2; exit 2;
}
[[ "$checkpoint" != *+* ]] || { echo "Checkpoint path may not contain '+'." >&2; exit 2; }
mkdir -p "$run"
python_bin=${PYTHON:-python}
export PYTHONPATH="$PWD:$PWD/leaderboard_eval:$PWD/scenario_runner:$PWD/team_code:$CARLA_ROOT/PythonAPI:$CARLA_ROOT/PythonAPI/carla${PYTHONPATH:+:$PYTHONPATH}"
"$python_bin" -c 'import carla' || { echo "Install the CARLA 0.9.15 Python API for this environment." >&2; exit 2; }
export ROUTES="$PWD/leaderboard_eval/data/V2Xbench_custom50_Town12.xml"
export SAVE_PATH="$(realpath "$run")/records"
export IS_BENCH2DRIVE=True PLANNER_TYPE=traj
export AGENT_FPS="${AGENT_FPS:-10}" USE_ROADSIDE="${USE_ROADSIDE:-1}"
mkdir -p "$SAVE_PATH"
exec "$python_bin" leaderboard_eval/leaderboard/leaderboard_evaluator.py \
  --routes "$ROUTES" --track SENSORS --repetitions 1 --traffic-manager-seed 0 \
  --checkpoint "$run/results.json" --debug-checkpoint "$run/live_results.txt" \
  --agent team_code/aurora_b2d_agent.py \
  --agent-config "adzoo/aurora/configs_V2Xbench/aurora_custom50_agent.py+$(realpath "$checkpoint")" \
  --port "${PORT:-30060}" --traffic-manager-port "${TM_PORT:-50060}" \
  --gpu-rank "${GPU_RANK:-0}" "$@"

#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 {supermimic|dynamimic} RUN_DIR [--dataset {lafan,grail,parkour}] [--env-input {auto,none,heightmap}] [training options]" >&2
  exit 2
fi
case "$1" in
  supermimic|mlp) backend=mlp ;;
  dynamimic|phys) backend=phys ;;
  *)
    echo "Usage: $0 {supermimic|dynamimic} RUN_DIR [--dataset {lafan,grail,parkour}] [--env-input {auto,none,heightmap}] [training options]" >&2
    exit 2 ;;
esac
run_dir=$2
shift 2
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export DYNAMIMIC_DATA_ROOT=${DYNAMIMIC_DATA_ROOT:-$project/../data}
export PYTHONPATH="$project/src:$project/../mjlab/src${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=${WANDB_MODE:-offline}
export MUJOCO_GL=${MUJOCO_GL:-egl}
interpreter=${DYNAMIMIC_PYTHON:-$project/.venv/bin/python}
if [[ ! -x $interpreter && -x $project/../runtime/bin/python ]]; then
  interpreter=${DYNAMIMIC_PYTHON:-$project/../runtime/bin/python}
fi
if [[ ! -x $interpreter ]]; then
  interpreter=${DYNAMIMIC_PYTHON:-python}
fi
for option in "$@"; do
  case "$option" in
    --runner.world-model-backend*|--runner.world_model_backend*)
      echo "Select the model with the first argument." >&2
      exit 2 ;;
  esac
done
exec "$interpreter" -m supermimic.scripts.train SuperMimic-GenCoord-A3-Vibe \
  --dataset lafan --run-dir "$run_dir" --num-envs 2048 --env.seed 42 \
  --runner.actor-obs proprio --runner.history-length 10 \
  --runner.wm.batch-size 1024 --runner.policy.batch-size 2048 \
  "$@" --runner.world-model-backend "$backend"

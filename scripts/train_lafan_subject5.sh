#!/usr/bin/env bash
# Train one A3 model on the 50 recordings from Subjects 1–4.
set -euo pipefail
if [[ $# -ne 2 || ! $1 =~ ^(supermimic|dynamimic)$ || ! $2 =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 {supermimic|dynamimic} SEED" >&2
  exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
manifest=${DYNAMIMIC_DATA_ROOT:-$root/data}/lafan_train_s1234/motion_cache.json
run="$root/runs/lafan_s1234_${1}_s${2}"
if [[ -e $run ]]; then
  echo "Run directory already exists: $run" >&2
  exit 1
fi
python_bin=${DYNAMIMIC_PYTHON:-$root/supermimic/.venv/bin/python}
if [[ ! -x $python_bin ]]; then python_bin=python; fi
PYTHONPATH="$root/scripts" "$python_bin" - "$manifest" <<'PY'
import sys
from pathlib import Path
from split_lafan_subject5 import check_cache
check_cache(Path(sys.argv[1]), range(1, 5), 50, 523390)
PY
exec "$root/supermimic/train.sh" "$1" "$run" \
  --motion-file "$manifest" --env.seed "$2" --runner.max-learner-cycles 40000

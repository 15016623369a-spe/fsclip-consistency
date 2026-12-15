#!/usr/bin/env bash
# Full study: 2 datasets x K in {1,4,8} x 3 seeds x lambda in {0,1,4,8}, then aggregate.
# Usage: bash scripts/run_grid.sh            (env: DATASETS, SHOTS, SEEDS, LAMBDAS to override)
set -euo pipefail
cd "$(dirname "$0")/.."
DATASETS=${DATASETS:-"flowers102 pets"}
SHOTS=${SHOTS:-"1 4 8"}
SEEDS=${SEEDS:-"1 2 3"}
LAMBDAS=${LAMBDAS:-"0 1 4 8"}
OUT=${OUT:-outputs/grid}
for ds in $DATASETS; do
  for k in $SHOTS; do
    python run_experiment.py --dataset "$ds" --shots "$k" --seeds $SEEDS --lambdas $LAMBDAS "$@" --out "$OUT" --cache "$OUT/cache/${ds}_K${k}"
  done
done
python aggregate.py --results "$OUT/results" --out "$OUT/summary"

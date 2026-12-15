#!/usr/bin/env bash
# One-command demo for the live presentation / screen recording.
#   bash scripts/demo.sh                 # Flowers102, K=4, λ=8, 30 epochs
#   bash scripts/demo.sh --epochs 20     # extra args are passed to demo.py
set -euo pipefail
cd "$(dirname "$0")/.."
echo "================ [0] code version ================"
if git rev-parse --git-dir >/dev/null 2>&1; then git log --oneline -n 5; fi
echo "================ [1] environment ================="
python scripts/env_check.py
echo "================ [2] run demo ===================="
python demo.py "$@"
LATEST=$(ls -td outputs/demo/*/ | head -n 1)
echo "================ [3] predict.py on 2 unseen images (all-class label space) ============"
IMGS=$(python -c "import json,sys;d=json.load(open('${LATEST}results.json'));print(' '.join(s['path'] for s in d['samples'][:2]))")
LAM=$(python -c "import json;d=json.load(open('${LATEST}results.json'));print('%g'%d['args']['lam'])")
python predict.py --ckpt "${LATEST}prompt_lam${LAM}.pt" --images $IMGS --classes all --topk 3
echo "outputs in: ${LATEST}"
ls -la "${LATEST}"

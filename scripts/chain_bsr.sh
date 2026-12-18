#!/bin/bash
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
PY=/home/bryce/mycelium/.venv/bin/python3
for arm in bsr bsr0; do for s in 1 2; do
  BSR_ARM=$arm BSR_SEED=$s $PY scripts/run_bsr.py --train
done; done
$PY scripts/run_bsr.py --tree

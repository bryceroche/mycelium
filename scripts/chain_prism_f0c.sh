#!/bin/bash
# Prism Form 0c: 8 runs (docs/V3_PRISM_FORM0C_PREREG.md)
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
for s in 0 1; do for v in "F0 1 0" "F0 0 0.4" "F0 1 0.4" "DLIN 1 0.4"; do set -- $v
  DEV=PCI+AMD P0_ENC=ADD P0_ARM=$1 P0_PRIOR=$2 P0_DROP=$3 P0_SEED=$s /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_f0.py
done; done

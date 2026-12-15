#!/bin/bash
# Prism Form 0: the remaining three runs after the DLIN unused-param crash (F0 s0 banked)
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
for r in "DLIN 0" "F0 1" "DLIN 1"; do set -- $r
  DEV=PCI+AMD P0_ARM=$1 P0_SEED=$2 /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_f0.py
done

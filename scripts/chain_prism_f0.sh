#!/bin/bash
# Prism Form 0: four GPU runs in sequence (docs/V3_PRISM_FORM0_PREREG.md)
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
for s in 0 1; do for a in F0 DLIN; do
  DEV=PCI+AMD P0_ARM=$a P0_SEED=$s /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_f0.py
done; done

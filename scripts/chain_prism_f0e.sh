#!/bin/bash
# Prism Form 0e: 4 runs (docs/V3_PRISM_FORM0E_PREREG.md); waits for Form 0d's chain
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
while systemctl --user is-active --quiet prism-f0d-chain; do sleep 20; done
for s in 0 1; do for a in CACHE DLIN; do
  DEV=PCI+AMD P0E_ARM=$a P0E_SEED=$s /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_f0e.py
done; done

#!/bin/bash
# Prism Form 0d: 8 runs (docs/V3_PRISM_FORM0D_PREREG.md); waits for Form 0c's chain
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
while systemctl --user is-active --quiet prism-f0c-chain; do sleep 20; done
for s in 0 1; do for v in "1 RAND" "0 ZIP" "0 TREE" "1 TREE"; do set -- $v
  DEV=PCI+AMD P0D_LANES=$1 P0D_CODES=$2 P0D_SEED=$s /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_f0d.py
done; done

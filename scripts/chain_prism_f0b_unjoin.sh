#!/bin/bash
# Prism Form 0b: 8 runs (docs/V3_PRISM_FORM0B_PREREG.md); waits for the Form 0 chain to release the GPU
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
while systemctl --user is-active --quiet prism-f0-chain3; do sleep 20; done
for s in 0 1; do for e in ADD BAG; do for a in F0 DLIN; do
  DEV=PCI+AMD P0_ARM=$a P0_ENC=$e P0_SEED=$s /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_f0.py
done; done; done

#!/bin/bash
# Prism Form 0f: phase seeds 1, 2 (docs/V3_PRISM_FORM0F_PREREG.md)
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
for ps in 1 2; do DEV=PCI+AMD P0F_PSEED=$ps /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_f0f.py; done

#!/bin/bash
# Prism Form 0f Amendment A: phase seeds 3, 4
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
for ps in 3 4; do DEV=PCI+AMD P0F_PSEED=$ps /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_f0f.py; done

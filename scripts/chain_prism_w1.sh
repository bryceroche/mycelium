#!/bin/bash
# Prism Weave W1: phase seeds 5, 6 (docs/V3_PRISM_WEAVE_W1_PREREG.md)
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
for ps in 5 6; do DEV=PCI+AMD W1_FIT=lbfgs W1_PSEED=$ps /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_w1.py; done

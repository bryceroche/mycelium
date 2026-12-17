#!/bin/bash
# F2X (docs/V3_PRISM_KNOTS_PREREG.md, Amendment B): F2 + OVER-UNDER and CROSSING lanes, seeds 5 and 6, with per-pass dumps.
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
for ps in 5 6; do DEV=PCI+AMD P0F_KNOT=2 W1_FIT=lbfgs W1_HEAD=fine W1_DUMP=1 W1_PSEED=$ps W1_TAG=PRISM_F2X_P1024_ps${ps} /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_w1.py; done

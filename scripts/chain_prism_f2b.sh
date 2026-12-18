#!/bin/bash
# V3_PRISM_BIND: F2B (bound roles, shared word codes) seeds 5, 6; then the control F2X at C = 0.001 on seed 5 (F2XC).
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
PY=/home/bryce/mycelium/.venv/bin/python3
for ps in 5 6; do DEV=PCI+AMD P0F_KNOT=3 W1_C=0.001 W1_FIT=lbfgs W1_HEAD=fine W1_DUMP=1 W1_PSEED=$ps W1_TAG=PRISM_F2B_P1024_ps${ps} $PY scripts/run_prism_w1.py; done
DEV=PCI+AMD P0F_KNOT=2 W1_C=0.001 W1_FIT=lbfgs W1_HEAD=fine W1_DUMP=1 W1_PSEED=5 W1_TAG=PRISM_F2XC_P1024_ps5 $PY scripts/run_prism_w1.py

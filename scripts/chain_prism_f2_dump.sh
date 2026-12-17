#!/bin/bash
# Re-run of F2 (seeds 5, 6) with W1_DUMP=1: per-pass probabilities for the pair-headroom read. Reproduction, not a new measurement:
# its ANS must match the banked F2 verdict (docs/V3_PRISM_FINE_F2_PREREG.md) or the dump is not the banked reader.
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
for ps in 5 6; do DEV=PCI+AMD W1_FIT=lbfgs W1_HEAD=fine W1_DUMP=1 W1_PSEED=$ps W1_TAG=PRISM_F2L_P1024_ps${ps}_dump /home/bryce/mycelium/.venv/bin/python3 scripts/run_prism_w1.py; done

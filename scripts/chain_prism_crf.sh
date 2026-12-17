#!/bin/bash
# Prism CRF (docs/V3_PRISM_CRF_PREREG.md): seed 6 witness (gated) + MU=1. (Seed 5 ran; the first chain's tee to /dev/stderr failed under systemd.)
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
PY=/home/bryce/mycelium/.venv/bin/python3; LOG=.cache/crf_wit6.log
DEV=PCI+AMD CRF_PSEED=6 CRF_WITNESS=1 $PY scripts/run_prism_crf.py > $LOG 2>&1; cat $LOG | grep "\[crf\]"
grep -q "W-2 .*PASS" $LOG
DEV=PCI+AMD CRF_PSEED=6 CRF_MU=1 $PY scripts/run_prism_crf.py

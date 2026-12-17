#!/bin/bash
# Prism CRF (docs/V3_PRISM_CRF_PREREG.md): seed 5 MU=1 (its witness passed), then seed 6 witness + MU=1.
set -eo pipefail
cd /home/bryce/mycelium-runs/minimal
PY=/home/bryce/mycelium/.venv/bin/python3
DEV=PCI+AMD CRF_PSEED=5 CRF_MU=1 $PY scripts/run_prism_crf.py
DEV=PCI+AMD CRF_PSEED=6 CRF_WITNESS=1 $PY scripts/run_prism_crf.py | tee /dev/stderr | grep -q "W-2 .*PASS"
DEV=PCI+AMD CRF_PSEED=6 CRF_MU=1 $PY scripts/run_prism_crf.py

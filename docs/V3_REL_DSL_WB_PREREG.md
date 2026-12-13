# V3 rel-DSL form 6: WRITE-BACK TRAINED (pinned 2026-12-13, before any run; Bryce's word given)

## 1. Why
Form 5 autopsy (`docs/V3_REL_DSL_WAVE_PREREG.md` §6-7): the waves learned a ONE-HOP read of givens (the anchors' flag phase; 11 shallow
gains, identical on both seeds) but barely read derived facts (notebook off: -0.025 DEEP; the stamp is not the blur). Depth <= 2 training is
solvable from givens in one hop, so nothing presses the waves to read derived facts. Write-back at inference was null, but the weights never
saw it. This form trains with it: the executor writes a derived fact in the givens' format, so a deep chain is the one-hop skill repeated.

## 2. The form (`RD_FORM=WB`; `scripts/run_rel_dsl_pure.py`)
WAVE verbatim (bus-honest breath, role codes, commit-at-fire, no readiness term; 16,641 params) + WRITE-BACK: each breath the var anchors are
rebuilt with a fired var's flag set to KNOWN (then band-limited by the prism as before), so the factor anchors see it too.
- Honest worry, stated: this moves part of the notebook's job into the input format (the alternation ruling, literally: the solver writes
  what is now known; the next breath reads it). It never names which factor is ready; the waves must still combine "all OTHER members
  known" across the bundle themselves.
- Witnesses (CPU, init): loss finite; dead grads rho2 / rb2 only; breath-9 plan == commit-at-fire replay (64/64). The switch is live at
  inference (the focus check's WRITEBACK row moved the grades), and default-off forms are unchanged (AS-TRAINED replays = saved grades).

## 3. Arms
WB s0, WB s1. References (banked): WAVE s0 / s1 DEEP 0.830 / 0.832; WAVENW s0 = trivial 0.855; NOTEBOOK BT 0.9534 / 0.9858.

## 4. Bars (`scripts/eval_rel_dsl_wb_verdict.py`)
- **RWB-1 THE WAVES CARRY PAST THE TRIVIAL PLAN:** DEEP >= 0.875 (WAVENW 0.855 + 0.020) on both seeds.
- **RWB-2 WRITE-BACK ADDS:** DEEP >= WAVE (same seed) + 0.020 on both seeds.
- **RWB-3 FIT:** TRAIN >= 0.957 on both seeds.
- **RWB-4 PARITY:** mean DEEP >= 0.9496.
- **PREDICTIONS:** RWB-1 PASS 30%; RWB-2 PASS 40%; RWB-3 PASS 35%; RWB-4 PASS 10%.
  If RWB-2 passes and RWB-1 fails: write-back helps but the drift (deep losses settling late onto never-ready factors) still costs; the frontier
  lens is the attribution arm after this.

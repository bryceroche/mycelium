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

## 5. Verdict (2026-12-13 17:06; chain `rdwb`; `docs/artifacts/rel_dsl_wb_verdict.json`)
**RWB-1 FAIL, RWB-2 FAIL, RWB-3 FAIL, RWB-4 FAIL.** WB s0 / s1: TRAIN 0.936 / 0.936, SHALLOW 0.953 / 0.958, DEEP 0.823 / 0.826 vs WAVE
0.830 / 0.832 (write-back trained adds nothing: -0.007 / -0.006). Predictions: all four FAIL calls hit (RWB-1 70%, RWB-2 60%, RWB-3 65%, RWB-4 90%).

## 6. Autopsy: a representability bug in the bus-honest breath (zero-GPU)
- **TRAIN is frozen at 0.936 = the same 3 items (11, 19, 20) in WAVE, WAVENW and WB.** Item 19 is a one-hop backward solve from givens
  (var 1 = 52 - 13 via f0, ready at breath 0), the very skill of the 11 shallow gains, yet no arm fits it on TRAIN. The representability law:
  flat across three trainings = structurally excluded.
- **Cause (code, form 4 onward):** `bus_breath` binds the message WITH the factor anchor (m_f * a_f). The anchor carries each member's
  random per-item symbol phase; only the CONJUGATE cancels it (the conjugate-mirror rule). Bound, "is member u given?" stays scrambled by
  symbol identities that change every problem.
- **Probe** (`scripts/autopsy_rel_dsl_anchor_conj.py`, `docs/artifacts/rel_dsl_anchor_conj_probe.json`; init params, breath-0 state as the
  engine builds it, 4 fresh symbol draws per item, ridge on Re/Im, held-out items): a factor's given-member count is linearly decodable
  with R^2 **0.356 as built vs 0.798 with conj(a_f)** (DEEP factors, n 9,800); MID 0.284 vs 0.802 (n 6,544). The engine's score is one linear
  functional (Re< . , U_p^H kappa >), so the as-built ceiling binds it.
- Next form: the conjugate anchor (m_f * conj(a_f) in the message and the score), everything else WB. Needs the word.

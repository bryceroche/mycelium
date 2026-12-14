# V3 rel-DSL: THE 16-BREATH READOUT, REGISTERED (pinned 2026-12-14, before seeds 2 / 3 exist; Bryce's word given for option 1)

## 1. Why
Form 9 (NOBIAS) passed GUARD + RN-1/2/3 at the trained 10 breaths; RN-4 failed. Its tail is breath-limited, and the same weights run longer
score 0.990 / 0.993 at NB 16 (docs/V3_REL_DSL_NOBIAS_PREREG.md §6). That number was chosen AFTER the NB-10 read, on the scoring split:
unbarred. A fresh symbol or shuffle draw cannot make it fresh: NOBIAS is symbol-free and order-clean (its scores are deterministic in the
items), and the rows file holds no further deep data (holdout: 25 items at depth >= 5, structures shared with train). The fresh draw is the
TRAINING PROCESS: two new seeds of the unchanged form, read at a budget pinned here.

## 2. The comparator, audited (zero-GPU; `scripts/audit_tgnotebook_breaths.py`, old harness rel_dsl_tg.py @ c8919a37, flags off)
TGNOTEBOOK (742,976 params) replays exactly (s0 0.9534) and is ORDER-CLEAN (shuffled identical at every row). At equal budgets
(frozen T6 buffers rebuilt for NB; exact at NB 10):
| NB | TGNOTEBOOK s0 / s1 | mean | NOBIAS s0 / s1 (unbarred) |
|---|---|---|---|
| 10 | 0.9534 / 0.9858 | 0.9696 | 0.9332 / 0.9180 |
| 12 | 0.9615 / 0.9879 | 0.9747 | 0.9636 / 0.9696 |
| 14 | 0.9646 / 0.9808 | 0.9727 | 0.9737 / 0.9808 |
| 16 | 0.9615 / 0.9757 | 0.9686 | 0.9899 / 0.9929 |
The comparator does not gain from extra breaths (plateau ~0.97); the parity bar of the earlier forms (0.9496) was not leak-inflated.
The flag on the ALTERNATION RULING's rel-DSL evidence is resolved for this comparator (tinygrad NOTEBOOK arm): order-clean.

## 3. Arms: NOBIAS s2, NOBIAS s3 (the form unchanged: 8000 steps, NB 10 in training, final checkpoint, no selection).
Readout: RD_NB=16 at inference (`scripts/score_rel_dsl_breaths.py`), ordered and shuffled; NB 10 from the run JSON.

## 4. Bars (`scripts/eval_rel_dsl_nb16_verdict.py`; seeds 2 and 3 only; seeds 0 / 1 chose the budget and are excluded)
- **GUARD (VOID if broken):** at NB 16 each seed's TRAIN and DEEP ordered vs shuffled differ by <= 0.005.
- **R16-1 KEEPS THE FIT:** TRAIN at NB 16 >= 0.98 on both seeds.
- **R16-2 THE FORM REPLICATES (NB 10):** DEEP >= 0.903 on both seeds (EDGE mean 0.883 + 0.020).
- **R16-3 THE TAIL IS BUDGET:** DEEP at NB 16 >= DEEP at NB 10 + 0.020 on both seeds.
- **R16-4 PARITY AT EQUAL BUDGET:** mean DEEP at NB 16 >= 0.9486 (TGNOTEBOOK NB-16 mean 0.9686 - 0.020; the rule of the earlier bars).
- **R16-5 PAST THE COMPARATOR:** mean DEEP at NB 16 >= 0.9886 (TGNOTEBOOK NB-16 mean + 0.020).
- **PREDICTIONS:** GUARD 95%; R16-1 90%; R16-2 70%; R16-3 80%; R16-4 80%; R16-5 45%.
- Scope: one fixture (rel-DSL depth2, cov 0.03125), the comparator's two seeds as the reference; a PASS on R16-5 says "at 16 breaths, on
  this rung", not that the wave engine dominates attention generally.

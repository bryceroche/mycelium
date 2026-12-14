# V3 rel-DSL form 9: NO ROLE PRIOR (pinned 2026-12-13, before any run; Bryce's word given; his gut: "map shuffle reduce")

## 1. Why (docs/V3_REL_DSL_EDGE_PREREG.md §6-7)
EDGE's deep failures are all never-fired vars; 0 wrong commits. The stuck vars concentrate in INV+alt (solved inversely, but the result of
another factor): stuck 55 / 66% vs 0.04% for RES. The learned per-role code score rb_r is a constant "prefer the factor you are the
result of" (~2.4-3.5 logits after tau). It lets the loss fit TRAIN (where ~1% of vars are INV+alt) without the waves carrying which factor
will be READY, and at depth the waves cannot overrule it. Equalizing rb at inference: DEEP 0.9332 on both seeds, order-clean.
The mandatory-road law: remove the bypass so the road (the waves) carries the decision.

## 2. The form (`RD_FORM=NOBIAS`): EDGE verbatim with ROLES off (no rb_r term in the pointer score; rb params gone). 7,681 params.
Init draws identical to EDGE's minus rb (witnessed). Witnesses (CPU): loss finite, dead grads rho2 only (no sub-role factors in the data);
EDGE's trained weights through the NOBIAS forward = DEEP 0.9332 / 0.9332 (= the inference surgery, ordered and shuffled).

## 3. Arms: NOBIAS s0, NOBIAS s1 (8000 steps, as EDGE). References: EDGE 0.8887 / 0.8775; EDGE-weights-no-rb 0.9332 / 0.9332;
order-free trivial 0.446; NOTEBOOK BT 0.9534 / 0.9858 (unaudited for ties, flagged).

## 4. Bars (`scripts/eval_rel_dsl_nobias_verdict.py`; the chain runs the audit + autopsy first)
- **GUARD (VOID if broken):** each NOBIAS seed's TRAIN and DEEP re-scored with factors shuffled differ from ordered by <= 0.005.
- **RN-1 KEEPS THE FIT:** TRAIN >= 0.98 on both seeds.
- **RN-2 THE ROAD WITHOUT THE PRIOR:** DEEP >= EDGE (same seed) + 0.020 on both seeds.
- **RN-3 THE TRAP OPENS:** INV+alt stuck-with-a-wrong-pick rate <= 0.25 on both seeds (EDGE 0.55 / 0.66; `autopsy_rel_dsl_invalt.py`).
- **RN-4 PARITY:** mean DEEP >= 0.9496 (comparator flagged; a PASS is reported with that caveat).
- **PREDICTIONS:** RN-1 PASS 85%; RN-2 PASS 55%; RN-3 PASS 55%; RN-4 PASS 20%. Trained NOBIAS above the 0.9332 surgery: 45%.
  Risk stated: the role phases rho_r still enter the wave scores (t1 is role-bound), so training can rebuild the result preference
  inside the waves; then RN-2 / RN-3 fail and the prior is not the lever but a symptom.

## 5. VERDICT (2026-12-13, chain done 21:48; `eval_rel_dsl_nobias_verdict.py`): GUARD PASS, RN-1/2/3 PASS, RN-4 FAIL
| arm | TRAIN | SHALLOW | MID | DEEP | d5 | d6 | d7 | d8 | d9 |
|---|---|---|---|---|---|---|---|---|---|
| NOBIAS s0 | 1.000 | 0.990 | 0.995 | 0.933 | 0.971 | 0.909 | 0.771 | 0.571 | 0.000 |
| NOBIAS s1 | 1.000 | 0.982 | 0.990 | 0.918 | 0.963 | 0.895 | 0.729 | 0.286 | 0.000 |
| EDGE s0 / s1 | 1.000 | 1.000 / 0.987 | 0.941 / 0.911 | 0.889 / 0.878 | | | | | |
- GUARD: shuffled re-score identical (TRAIN 1.000 / 1.000, DEEP 0.9332 / 0.9180). RN-2: +0.044 / +0.040. RN-3: INV+alt stuck-wrong
  0.050 / 0.096 (EDGE 0.55 / 0.66). RN-4: mean 0.9256 < 0.9496. Predictions RN-1 85 / RN-2 55 / RN-3 55 / RN-4 20%: all on the likely
  side. Trained vs the 0.9332 surgery: s0 equal (0.9332), s1 below (0.918). Training without the prior holds the surgery's level; it does not beat it.
- **Per depth (n 680 / 220 / 70 / 14 / 4):** the gain is d5 (+46 / +47 items) and d6 (+6 / +4); **d7+ regress on both seeds**
  (-8 / -11 of 88 items).
- **Autopsies (zero-GPU):** stuck deep vars 286 / 360 (EDGE 466 / 482); starved 149 / 182 (EDGE 315 / 320); ready-missed 137 / 178
  (EDGE 151 / 162); 0 wrong commits; every failed item still holds a never-fired var. The deep unknown share is STILL FALLING at the last
  breath (stuck 411 -> 286 / 513 -> 360 at breath 9; EDGE stalled: 529 -> 466). Flips ~0.25 at breaths 5-9 (uncommitted pointers wander).

## 6. UNBARRED READ: MORE BREATHS AT INFERENCE (zero-GPU; breaths weight-tied; RD_NB at eval; the prism band schedule and the stamp
clock stretch with NB as built). NOBIAS checkpoints, ordered = shuffled at every row:
| NB | DEEP s0 | DEEP s1 | d7 s0 / s1 | d8+ s0 / s1 | TRAIN |
|---|---|---|---|---|---|
| 10 (trained) | 0.9332 | 0.9180 | 0.771 / 0.729 | 0.444 / 0.222 | 1.000 |
| 12 | 0.9636 | 0.9696 | 0.843 / 0.900 | 0.722 / 0.556 | 1.000 |
| 14 | 0.9737 | 0.9808 | 0.900 / 0.929 | 0.778 / 0.667 | 1.000 |
| 16 | **0.9899** | **0.9929** | 0.971 / 0.971 | 0.889 / 0.889 | 1.000 |
- **Read:** with the deadlock prior gone, the deep tail is BREATH-LIMITED: the same weights, run longer, keep firing correctly
  (0 wrong commits); the d7+ "regression" at NB 10 is the budget. This is the diffusion form (every breath advances every step; weight-tied
  breaths extrapolate past the trained count).
- **NOT a parity claim:** chosen after seeing the NB-10 result, on the scoring split, against a comparator (TGNOTEBOOK, NB 10) that was
  not given more breaths and is unaudited for ties. A claim needs a pinned bar: the NB-16 readout pinned before any re-read on a fresh draw,
  and the comparator at the same budget.

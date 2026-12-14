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

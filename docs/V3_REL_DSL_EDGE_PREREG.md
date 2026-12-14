# V3 rel-DSL form 8: SYMBOL-FREE EDGES (pinned 2026-12-13, before any run; Bryce's word given; his gut: "one step, not two")

## 1. Why
Form 7 (CONJ) passed RC-1/2/3 (DEEP 0.885 / 0.880) but its leftover deep errors are vars that cannot see their ready factor: on the fixed
never-committed population the pointer entropy rises (0.10 -> 0.18). In CONJ each var's random per-item symbol is bound into its state and
unbound one hop later by conj(a_f) (a KEYRING: every member's key at once, crosstalk ~ sqrt(n)). On a typed graph the incidence already carries
identity, so the symbol does a job the structure has done and leaves only crosstalk.

## 2. The form (`RD_FORM=EDGE`): CONJ verbatim with NO symbol phase: var anchors = the flag only; factor anchors = unit(sum_r roles) x op;
identity = the edges (incidence) + the prism's graph-spectral position. theta removed: 8,449 params (CONJ 16,641).
Pre-flight (CPU, init; `scripts/preflight_rel_dsl.py`, `docs/artifacts/rel_dsl_preflight_{CONJ,EDGE}.json`):
- RELABEL (canonical §14): max |logit difference| across two symbol draws: EDGE 0.0 (exactly invariant) vs CONJ 3.61.
- DECODE: a factor's given-member count, held-out items, 4 symbol draws: R^2 EDGE 0.976 vs CONJ 0.761.
- loss finite; dead grads rho2 / rb2 only; breath-9 plan == commit-at-fire replay.

## 3. Arms: EDGE s0, EDGE s1. References (banked): CONJ 0.885 / 0.880 DEEP; trivial 0.855; NOTEBOOK BT 0.9534 / 0.9858.

## 4. Bars (`scripts/eval_rel_dsl_edge_verdict.py`)
- **RE-1 KEEPS THE FIT:** TRAIN >= 0.98 on both seeds.
- **RE-2 PAST THE TRIVIAL PLAN:** DEEP >= 0.875 on both seeds.
- **RE-3 THE EDGES ADD:** DEEP >= CONJ (same seed) + 0.020 on both seeds.
- **RE-4 PARITY:** mean DEEP >= 0.9496.
- **PREDICTIONS:** RE-1 PASS 80%; RE-2 PASS 70%; RE-3 PASS 40%; RE-4 PASS 15%.
  Risk stated: with no symbol, vars of the same flag start identical; any distinction the score needs beyond incidence and spectral position
  is gone (none should be needed on a typed graph, which is the claim under test).

## 5. VERDICT (2026-12-13, chain done 20:13; `eval_rel_dsl_edge_verdict.py`): RE-1 PASS, RE-2 PASS, RE-3 FAIL, RE-4 FAIL
| arm | TRAIN | SHALLOW | MID | DEEP | d5 | d6 | d7 | d8 | d9 |
|---|---|---|---|---|---|---|---|---|---|
| EDGE s0 | 1.000 | 1.000 | 0.941 | 0.889 | 0.903 | 0.882 | 0.843 | 0.714 | 0.250 |
| EDGE s1 | 1.000 | 0.987 | 0.911 | 0.878 | 0.894 | 0.877 | 0.814 | 0.500 | 0.500 |
| CONJ s0 / s1 | 1.000 | 0.987 / 0.992 | 0.925 / 0.922 | 0.885 / 0.880 | | | | | |
- RE-3: DEEP minus CONJ (same seed) = +0.004 / -0.002: EDGE TIES CONJ at half the params (8,449 vs 16,641), now exactly relabel-invariant.
  Predictions: RE-1 80% / RE-2 70% / RE-3 40% / RE-4 15%: all four landed on the likely side.
- Texture (one seed, not a claim): s0 DEEP was 0.925 at step 2000 and slid to 0.889 as loss went to 0 (s1: 0.868 -> 0.883 -> 0.878).
- **Entropy read (zero-GPU, `autopsy_rel_dsl_entropy.py EDGE 0,1`):** never-committed deep vars 466 / 482 (CONJ 492 / 486): UNCHANGED.
  The deep unknown share stalls at ~0.05 from breath 7 on (falls ~0.19/breath until breath 5). On the fixed never-committed population
  entropy still HEATS 0.109 -> 0.282 (s1 0.122 -> 0.183); flips ~0.15-0.22 by breaths 6-9: the same signature as CONJ.
- **Read:** form 7's stated cause is REFUTED: the symbol's keyring crosstalk was not what kept the stuck vars from landing (removing the
  symbol removed none of them). The symbol was carrying nothing (tie at half the params, invariance by construction), so EDGE is the
  base forward under the compatibility ruling. The stuck ~5% are a different mechanism: they stop firing around breath 6, before the
  breath budget runs out. Next is a zero-GPU autopsy of those vars (is their gold factor ready in the notebook and unfired, or is it
  starved by a wrong upstream commit?) before any new form.

## 6. STUCK-VAR AUTOPSY (zero-GPU; `autopsy_rel_dsl_stuck.py`, `autopsy_rel_dsl_deadlock.py`; `docs/artifacts/rel_dsl_stuck_EDGE.json`)
- **Every commit is right:** 0 wrong commits and 0 "wrong-ready" vars on either seed: a factor whose other vars are all known always
  computes v exactly (the notebook is a perfect certificate). **Every failed item contains a stuck var** (deep 110/110, 121/121), and
  no item fails with all its vars committed. The whole DEEP gap is vars that never fire.
- Stuck deep vars (s0 / s1): READY-MISSED 151 / 162 (a ready gold factor exists and the pointer is elsewhere: the root errors),
  STARVED 315 / 320 (no incident factor ready: downstream of other stuck vars).
- **Deadlock:** 265 / 466 and 309 / 482 stuck vars sit in a WAIT-FOR CYCLE (v's pick waits on u, whose pick waits ... on v).
  285 / 466 and 273 / 482 point at a factor IN THEIR GOLD SET: each per-var pick is "right" for the loss, but jointly the plan is cyclic.
- READY-MISSED is not lateness: the gold factor was ready by breath 1-3 for 57 / 151 (70 / 162) of them, and the pointer never moved.
  35 / 40 became ready only at the last breath (out of budget).
- Band intervention (all 3 prism bands from breath 0, inference only, off-distribution): DEEP 0.863 / 0.833 (schedule 0.889 / 0.878).
  The trained schedule is load-bearing. This does not attribute the stall to band onset.
- **Read:** the training target is "any factor in v's gold set" (t["ok"], every factor that computes v in SOME order). The fire rule
  needs "a gold factor that is READY now". The per-var loss is blind to the joint plan's direction, so two vars can each point
  across the same link at the other and both be counted right while neither can fire. That target mismatch is the candidate root cause
  (representability: no term in the loss distinguishes a fireable pick from a deadlocking gold pick). Candidate form 9: a per-breath
  target of the gold factors READY at that breath, a label in the loss, never an input (unpinned; needs the word).

## 7. CORRECTION + THE ROLE PRIOR + A FIXTURE AUDIT (2026-12-13, zero-GPU; Bryce's gut: "map shuffle reduce")
- **§6's "Read" is WRONG and is struck.** Every derived var has exactly ONE gold factor (multi-gold share 0.000 on all four splits), so
  the target was never "any factor in some order". The old loss already pointed each var at its single producer. The form-9 candidate
  built on it (a per-breath ready-gold target, "RTGT") was implemented, witnessed and WITHDRAWN before any run: on TRAIN, the converged
  EDGE checkpoints have loss 0.0000 under both targets (no gradient left to give).
- **The 2-cycles are one var grabbing its neighbour's producer:** 248 / 252 (s0) and 287 / 287 (s1) of the 2-cycles are two stuck vars
  pointing at the SAME factor. Longer cycles: ~20 in all.
- **Who gets stuck** (`autopsy_rel_dsl_invalt.py`): stuck with a non-gold pick, by gold class (deep, s0 / s1):
  RES 0.0004 / 0.0004 (n 7,704); RES+alt 0.017 / 0.019 (n 425); INV 0.037 / 0.039 (n 1,382); **INV+alt 0.55 / 0.66** (n 218: solved
  inversely, but the RESULT of some other factor). TRAIN holds ~3 such vars (~1% of 310).
- **The shortcut is a parameter:** the per-role code score rb_r (A, R, M) = (-0.125, -0.011, 0.016) / (-0.076, 0.090, 0.013) x tau ~21,
  i.e. "prefer the factor you are the RESULT of" by ~2.4-3.5 logits. Equalizing rb at inference (no retraining): **DEEP 0.9332 on both
  seeds** (+0.044 / +0.056; items fixed 68 / 92, broken 24 / 37); TRAIN 1.000, SHALLOW 0.990, MID 0.995 / 0.992.
- **FIXTURE AUDIT (`audit_rel_dsl_factor_order.py`):** the depth2 items list factors in SOLUTION ORDER. A model-free rule "pick the first
  incident factor" scores TRAIN 0.979 / SHALLOW 0.958 / MID 0.998 / DEEP 0.999 (gold == first incident factor for 100% of deep vars). The
  engine is permutation-equivariant over factors, so order can reach a score only through EXACT TIES at argmax (first index wins).
  Re-scored on the same items with each item's factors shuffled (seeded; ok remapped; gold plan still executes 1.000):
  EDGE 0.8887 / 0.8775, CONJ 0.8846 / 0.8796, WAVE 0.830, BUS 0.429, READY 0.474 deep = IDENTICAL to ordered (banked verdicts clean);
  the rb-equalized EDGE 0.9332 = identical (real). With the waves ALSO off (all ties) the ordered score is 0.999 and the shuffled 0.000.
  **WAVENW, the "trivial result plan" reference, IS leak-inflated:** 0.855 -> 0.417 shuffled (TRAIN 0.936 -> 0.766). Its non-result vars
  fell back to the first index. The order-free trivial plan (result, else random) is DEEP 0.446 (5 draws). Every "past the trivial plan"
  bar banked (RC-2, RE-2) used the inflated 0.855, so those PASSes stand a fortiori.
- **FLAGGED, not resolved:** the parity comparator (TGNOTEBOOK 0.9534 / 0.9858, the 0.9496 bar) and the ALTERNATION RULING's rel-DSL
  evidence (NOTEBOOK 0.994 vs VANILLA 0.724) were made by the older harness on this fixture and are not yet audited for tie-breaking.
  From here every rel-DSL verdict carries the shuffled re-score as a guard.

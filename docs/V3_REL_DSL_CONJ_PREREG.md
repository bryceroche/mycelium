# V3 rel-DSL form 7: THE CONJUGATE ANCHOR (pinned 2026-12-13, before any run; Bryce's word given)

## 1. Why
Form 6 autopsy (`docs/V3_REL_DSL_WB_PREREG.md` §6): since form 4 the message was bound WITH the factor anchor (m_f * a_f), so each member's
random per-item symbol never cancels; a factor's given-member count is linearly decodable at R^2 0.36 as built vs 0.80 with conj(a_f).
TRAIN froze at 0.936 (items 11 / 19 / 20) across three forms; item 19 is a one-hop given solve.

## 2. The form (`RD_FORM=CONJ`): WB verbatim with a_f -> conj(a_f) inside `bus_breath` (the message, the score's self term, the
self-exclusion sum). 16,641 params.
Witnesses (CPU, init): pulled-back score = direct per-pair score with conj(a_f) (max |d| 2.0e-7); state = direct (1.4e-6); BUS unchanged
(1.19e-7 / 1.23e-6 as before); loss finite; dead grads rho2 / rb2 only; breath-9 plan == commit-at-fire replay.

## 3. Arms: CONJ s0, CONJ s1. References (banked): WB 0.823 / 0.826 DEEP; WAVENW = trivial 0.855; NOTEBOOK BT 0.9534 / 0.9858.

## 4. Bars (`scripts/eval_rel_dsl_conj_verdict.py`)
- **RC-1 THE LOCK OPENS:** TRAIN >= 0.957 on both seeds (one of the three frozen items, at least, on each seed).
- **RC-2 CARRY PAST THE TRIVIAL PLAN:** DEEP >= 0.875 on both seeds.
- **RC-3 THE CONJUGATE ADDS:** DEEP >= WB (same seed) + 0.020 on both seeds.
- **RC-4 PARITY:** mean DEEP >= 0.9496.
- **PREDICTIONS:** RC-1 PASS 55%; RC-2 PASS 35%; RC-3 PASS 45%; RC-4 PASS 12%.
  Caveat: R^2 0.80 is a linear upper bound at breath 0 with init weights; crosstalk grows with factor size; the score is one linear functional.

## 5. Verdict (2026-12-13 18:50; chain `rdc`; `docs/artifacts/rel_dsl_conj_verdict.json`)
**RC-1 PASS, RC-2 PASS, RC-3 PASS, RC-4 FAIL. The first wave form to beat the trivial plan.**

| arm | TRAIN | SHALLOW | MID | DEEP | d5 | d6 | d7 | d8 | d9 |
|---|---|---|---|---|---|---|---|---|---|
| CONJ s0 | 1.000 | 0.987 | 0.925 | **0.885** | 0.896 | 0.882 | 0.843 | 0.643 | 0.750 |
| CONJ s1 | 1.000 | 0.992 | 0.922 | **0.880** | 0.900 | 0.868 | 0.786 | 0.643 | 0.500 |
| WB s0 / s1 | 0.936 | 0.953 / 0.958 | 0.867 / 0.869 | 0.823 / 0.826 | | | | | |
| WAVENW (trivial) | 0.936 | 0.935 | 0.872 | 0.855 | 0.865 | 0.855 | 0.814 | 0.714 | 0.500 |

DEEP +0.030 / +0.025 over the trivial plan (both seeds past the +0.020 bar); +0.062 / +0.054 over WB; MID +0.053 / +0.050; the three
frozen TRAIN items open (1.000). Parity gap: mean DEEP 0.883 vs the bar 0.9496 (NOTEBOOK BT 0.9696). The gain still thins with depth
(d8 0.643 vs the trivial plan's 0.714 on both seeds; d7-d9 n is small). Predictions: RC-1 PASS 55% hit; RC-2 PASS 35% hit; RC-3 PASS 45% hit;
RC-4 FAIL 88% hit. One sign (the conjugate-mirror rule restored) moved DEEP by +0.06: forms 4-6 were measured through a scrambled lock.

## 6. Entropy read (zero-GPU; `scripts/autopsy_rel_dsl_entropy.py`, `docs/artifacts/rel_dsl_entropy_CONJ.json`, WB for contrast)
DEEP, s0 (s1 agrees): pointer entropy of uncommitted vars 0.047 at breath 0 (WB 0.265); share still uncommitted at breath 9 0.051 (WB 0.094);
never-committed vars 492 / 486 (WB 915). On the FIXED population of never-committed vars entropy RISES 0.095 -> 0.184 (s1 0.100 -> 0.163) and
flips climb to ~0.2 by breaths 7-9: the stuck vars start confident on a factor that never becomes ready and grow LESS sure, never landing.
**Read:** the leftover deep errors are not late sloshing that a cooling tau would settle (cooling would freeze them on the wrong factor);
they are vars that cannot see their ready factor at depth. Next single change: symbol-free edges (the crosstalk source), not a tau schedule.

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

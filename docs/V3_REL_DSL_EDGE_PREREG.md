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

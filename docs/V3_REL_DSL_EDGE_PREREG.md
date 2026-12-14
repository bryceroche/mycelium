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

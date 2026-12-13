# rel-DSL pure engine, form 2: the ROLE route (pinned before any run, 2026-12-13 07:59; Bryce: "word given!")

**Diagnosis under test** (docs/V3_REL_DSL_PURE_PREREG.md §7): the pure engine has no route for a content-independent preference
(result-role pick 0.56 at ~1.8 candidates = chance; TRAIN 0.34). Representability law: open the route structurally, add no training.

## 1. The change (one, nothing else)
Form ROLE = PURE + a per-role score term against the frozen code: b_r = Re< e^{i phi_r}, kappa > / P (phi_r a learned phase vector per
role: argument / result / minuend; 3 x 256 = 768 params). The pointer logit becomes tau * sum_r [v holds role r in f] (s_r(v, f) + b_r).
A learned phase meets only a frozen code (canonical). Everything else as PURE (prism on, same data / loss / steps / lr / seeds).

## 2. Bars (`scripts/eval_rel_dsl_role_verdict.py`)
- **RR-1 THE DIAGNOSIS:** TRAIN >= 0.80 on BOTH seeds AND the result-role pick rate on TRAIN derived vars >= 0.90 on both (was 0.34 /
  0.56). FAIL = the diagnosis is wrong (the gap is elsewhere).
- **RR-2 BEYOND THE PRIOR:** DEEP >= 0.905 on both seeds (the trivial result plan 0.855 + 0.050): the content route adds to the role prior.
- **RR-3 PARITY:** mean DEEP >= 0.9496 (NOTEBOOK BT 0.9696 - 0.020).
- Reported: SHALLOW / MID / DEEP by depth, breath-0 vs breath-9 per-var accuracy (do the breaths work?).
- **PREDICTIONS:** RR-1 PASS 75%; RR-2 FAIL 65%; RR-3 FAIL 85%.

## 3. CPU gate (PASS)
PURE's init draws unchanged under ROLE (rb0..2 drawn after); params 18,945; live grads on every parameter except rho2 / rb2 (the
minuend role): a DATA fact, not a bug: 0 sub factors in TRAIN / SHALLOW / DEEP, 1 in MID; the role is idle in every form.

## 4. VERDICT (2026-12-13; docs/artifacts/rel_dsl_role_verdict.json): RR-1 FAIL, RR-2 FAIL, RR-3 FAIL (as pinned)
| arm | TRAIN | SHALLOW | MID | DEEP | per-var b0 / b9 (TRAIN) | result pick |
|---|---|---|---|---|---|---|
| PURE s0 (form 1) | 0.340 | 0.258 | 0.121 | 0.013 | 0.742 / 0.748 | 0.561 |
| ROLE s0 | 0.681 | 0.646 | 0.528 | 0.451 | 0.929 / 0.945 | 0.768 |
| ROLE s1 | 0.702 | 0.635 | 0.532 | 0.432 | 0.945 / 0.948 | 0.768 |
- The route opened: DEEP 0.013 -> 0.44 (both seeds), per-var 0.74 -> 0.95. Still far below the trivial plan (0.855).
- **A mis-pinned clause (mine):** RR-1's "result pick >= 0.90" was unreachable: on TRAIN the gold factor is the result factor for
  exactly 0.758 of derived vars and NEVER shares the gold set with another factor (DEEP 0.836), so a perfect model picks it 0.758. Both
  seeds pick 0.768 ~ the gold rate. RR-1 fails anyway on its TRAIN clause (0.68 / 0.70 < 0.80); the verdict stands as pinned.
- **Reading:** per-var 0.95 but problem-level TRAIN 0.69: the misses are the ~24% of vars whose gold is NOT their result factor (the
  factor that determines them EARLIEST, which depends on what is already known). Breath 0 ~ breath 9 again: the notebook does not
  reach the choice. Same disease as form 1: known-ness enters only as a phase multiplied into bundles of freshly drawn symbol
  phases, so "this factor's other vars are known" has no route to the score. Next form (needs the word): a READINESS route,
  structural, like the role route.

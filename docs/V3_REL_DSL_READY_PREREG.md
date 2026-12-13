# rel-DSL pure engine, form 3: the READINESS route (pinned before any run, 2026-12-13 09:52; Bryce: "word given!")

**Diagnosis under test** (docs/V3_REL_DSL_ROLE_PREREG.md §4): known-ness has no route to the score (breath 0 = breath 9; the misses
are the ~24% of vars whose gold is the factor that determines them EARLIEST).

## 1. The change
READY = ROLE + the readiness route: per (v, f), the notebook's certificate "k of f's n other vars are known" (discrete, no gradient,
re-read every breath as the notebook fills) enters the score as  ready(v, f) * b_all + (k / n) * b_frac,  with b_all, b_frac learned
phases scored against the frozen code (as the role route; 512 params). CPU gate: ROLE unchanged by the edit (same draws, logits
identical); the formula agrees with the executor's fire rule on 6,555 / 6,555 (v, f) pairs at breath 0 (47 TRAIN + 300 DEEP items).
**Control READYNW** (Neon's): READY with the wave content score off (only role + readiness terms reach the pointer).
**Caveat (stated before the run):** the readiness certificate is the SOLVER's (Juliet writes back what is known; the alternation
ruling). A pass shows the alternation loop works; it does not show the waves discover readiness. RD-4 reads what the waves add.

## 2. Arms: READY s0, s1; READYNW s0. Same data / loss / steps / lr; prism on.

## 3. Bars (`scripts/eval_rel_dsl_ready_verdict.py`)
- **RD-1 THE BREATHS WAKE:** TRAIN >= 0.90 AND per-var accuracy (TRAIN) breath 9 - breath 0 >= +0.02, both seeds.
- **RD-2 BEATS THE TRIVIAL PLAN:** DEEP >= 0.905 on both seeds (0.855 + 0.050).
- **RD-3 PARITY:** mean DEEP >= 0.9496 (NOTEBOOK BT 0.9696 - 0.020).
- **RD-4 THE WAVES CARRY:** DEEP READY s0 - READYNW s0: CARRY >= +0.020; HURT <= -0.020; else EQUIVALENT (= passengers).
- **PREDICTIONS:** RD-1 PASS 65%; RD-2 PASS 55%; RD-3 FAIL 65%; RD-4 EQUIVALENT 45% / CARRY 35% / HURT 20%.

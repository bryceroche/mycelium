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

## 4. Verdict (2026-12-13 11:24; chain `rdy`; `docs/artifacts/rel_dsl_ready_verdict.json`)
**RD-1 FAIL, RD-2 FAIL, RD-3 FAIL, RD-4 HURT (-0.383).**

| arm | TRAIN | SHALLOW | MID | DEEP | result pick | per-var b0 -> b9 |
|---|---|---|---|---|---|---|
| READY s0 | 0.638 | 0.674 | 0.537 | 0.473 | 0.768 | 0.994 -> 0.939 |
| READY s1 | 0.723 | 0.622 | 0.544 | 0.449 | 0.768 | 0.990 -> 0.952 |
| READYNW s0 (pointer score zeroed) | 0.936 | 0.935 | 0.872 | 0.855 | -- | -- |
| trivial result plan (zero-GPU, this split) | 0.936 | 0.935 | 0.872 | 0.855 | 0.758 gold | -- |

Predictions: RD-1 PASS 65% miss; RD-2 PASS 55% miss; RD-3 FAIL 65% hit; RD-4 HURT 20% hit.

**Read.**
1. **The no-waves arm IS the trivial plan**, identical on every split and every depth (d5..d9 0.865/0.855/0.814/0.714/0.500).
   The frozen-code route (role + readiness) learned "pick the result factor" and nothing else. Readiness adds nothing to that plan:
   the executor already fires in readiness order, so a readiness term can only help where the gold pick is NOT the result factor
   (24% of TRAIN derived vars), and there it carries no information about WHICH non-result factor is right.
2. **The waves are active noise.** With the content score on, TRAIN drops 0.936 -> 0.64/0.72 (so this is not generalization,
   it is fit), and per-var accuracy FALLS over the breaths (0.99 at breath 0 -> 0.94/0.95 at breath 9). The breaths do not refine
   the state; they degrade it. Forms 1-3 share this: the learned content route never beats a frozen rule, and here it measurably harms it.
3. **Caveat (pinned in §1):** the readiness certificate is the solver's; this form tested the alternation loop's plumbing, not
   wave discovery. The plumbing is fine (NW = trivial plan to the third decimal); the content route is the disease.

**Next (zero-GPU first, no run without the word):** autopsy why the wave score hurts on TRAIN: (a) logit-scale census per breath
(content term vs code terms, the pre/post-knob law), (b) on the 24% non-result gold picks, does the content score rank the gold
factor above chance at breath 0 vs breath 9, (c) state distance from the anchor per breath (the bounce-back measurement, §13).
A FAIL closes this form, not the line.

## 5. Bus autopsy (zero-GPU, 2026-12-13; `scripts/autopsy_rel_dsl_bus.py`, `docs/artifacts/rel_dsl_bus_autopsy.json`)
CPU re-run of the trained forward (asserted equal to the trained forward's logits), READY s0/s1, TRAIN fixed batch.
Unbinding role r from factor f's message, coherence with the packet of the var holding r (|<., t_v>|/P; random floor 0.055):

| stage | s0 (b0 / b9) | s1 (b0 / b9) |
|---|---|---|
| RAW bundle * conj(rho_r) (honest bus) | 1.002 / 0.998 | 1.004 / 0.995 |
| unit() per plane, then unbind | 0.599 / 0.598 | 0.600 / 0.597 |
| as built: U_f + anchor bind, then unbind | **0.053 / 0.055** | **0.056 / 0.057** |

1. **The bus read is dead at every breath, from breath 0.** No crosstalk piles up across breaths: the as-built read sits on the random floor
   from the start. Cause (code): a plane-mixing unitary (Householder U_f) sits BETWEEN the role bind and the conjugate unbind; a per-plane
   phase bind does not commute with it, so conj(rho_r) unbinds nothing. Per-plane unit() on the bundle costs a further 40% of the
   coherent term (magnitude discarded). There is no cleanup after the read.
2. **Content signal is a transient, not static.** Content-only argmax on the 75 hard vars (gold excludes the result factor; chance 0.812):
   0.77-0.80 at b0, peak 0.96 / 0.93 at b3, back to chance by b8-9. All derived vars: 0.72 -> 0.89/0.90 (b3-4) -> 0.70/0.76 (b9).
   Whatever carries it is not an honest bus read (cf. the 12-12 crosstalk autopsy: the engine lives on address-pattern cross terms).
3. **Scale:** content std 0.04-0.08 vs code std 0.14-0.34 per breath; the content term is the smaller voice and still costs 0.38 DEEP.
4. **Bounce-back metric uninformative as defined:** the state is the anchor BOUND with U(messages), so its coherence with the anchor is
   the floor by construction (0.055 after b0). Rebound must be read by unbinding the anchor first. Struck, not banked.

**Next form (needs the word): a bus-honest breath.** bind role -> bundle (magnitude kept) -> unbind with the conjugate BEFORE any unitary
-> clean-up snap against a frozen codebook -> only then a learned map on the cleaned packet. The RAW row above is the target read.

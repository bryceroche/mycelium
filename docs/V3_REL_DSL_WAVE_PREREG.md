# V3 rel-DSL form 5: THE WAVES CARRY READINESS (pinned 2026-12-13, before any run; Bryce's word given)

## 1. Why
Form 4 autopsy (`docs/V3_REL_DSL_BUS_PREREG.md` §6): with the solver's readiness term in the score plus commit-at-fire, every trained
arm (no-waves included) solves every split (1.000): the rung was forward chaining and the waves had no job. Remove the readiness term;
keep the executor's certificate only where it belongs (commit). Which factor will be ready must now travel along the graph as waves.

## 2. The form (`RD_FORM=WAVE`; `scripts/run_rel_dsl_pure.py`)
- The bus-honest breath (form 4, `bus_breath`) + role code terms; NO readiness term (rd_all / rd_frac absent); 16,641 params.
- COMMIT-AT-FIRE in the forward: when the notebook fires var v (its chosen factor's other vars all known), v's pick is frozen for every
  later breath (logits = the fired one-hot, no grad). The pinned readout (breath 9 argmax) therefore = the committed plan
  (witness: equal to the numpy commit-at-fire replay on 64/64 DEEP items at init); never-fired vars read their breath-9 pick.
- The executor still certifies every commit (it never says which factor WILL be ready; it says when a pick is already ready).
- Control WAVENW s0: WAVE with the wave content score zeroed (role code + commit only).
- Witnesses (CPU, init): loss finite; dead grads WAVE = rho2 / rb2 only (no sub ops); WAVENW = all but the role codes and tau (by design).
- Known exploit, stated: commit-at-fire rewards a pick that is ready at SOME breath, so a breath-varying search (try the result factor,
  then another) can beat the role rule without propagating known-ness. Random picks under this readout: DEEP 0.434 (§6 of form 4).

## 3. Arms
WAVE s0, WAVE s1, WAVENW s0. Reference points: trivial result plan DEEP 0.855; random-pick commit 0.434; NOTEBOOK BT 0.9534 / 0.9858.

## 4. Bars (`scripts/eval_rel_dsl_wave_verdict.py`)
- **RW-0 CONTROL BEHAVES:** WAVENW s0 DEEP within +-0.020 of 0.855 (a witness on the control, not a claim).
- **RW-1 THE WAVES CARRY:** DEEP >= WAVENW s0 + 0.020 on BOTH seeds.
- **RW-2 BEATS THE TRIVIAL PLAN:** DEEP >= 0.875 on both seeds.
- **RW-3 FIT:** TRAIN >= 0.957 on both seeds (trivial 0.936 + 0.020).
- **RW-4 PARITY:** mean DEEP >= 0.9496.
- **PREDICTIONS:** RW-0 PASS 80%; RW-1 PASS 25%; RW-2 PASS 25%; RW-3 PASS 35%; RW-4 PASS 8%.
  Why low: forms 1-4 never showed the learned content route beating a frozen rule; the honest bus is untested without the crutch, and
  the known-code is bound with each var's anonymous state (readiness is not linearly readable off a bundle without unbinding it).

## 5. Verdict (2026-12-13 15:10; chain `rdw`; `docs/artifacts/rel_dsl_wave_verdict.json`)
**RW-0 PASS (control = 0.855 exactly); RW-1 FAIL; RW-2 FAIL; RW-3 FAIL; RW-4 FAIL.**

| arm | TRAIN | SHALLOW | MID | DEEP | d5 | d6 | d7 | d8 | d9 |
|---|---|---|---|---|---|---|---|---|---|
| WAVE s0 | 0.936 | 0.956 | 0.866 | 0.830 | 0.849 | 0.823 | 0.743 | 0.571 | 0.500 |
| WAVE s1 | 0.936 | 0.961 | 0.865 | 0.832 | 0.853 | 0.818 | 0.757 | 0.571 | 0.250 |
| WAVENW s0 | 0.936 | 0.935 | 0.872 | 0.855 | 0.865 | 0.855 | 0.814 | 0.714 | 0.500 |

Predictions: RW-0 PASS 80% hit; RW-1 FAIL 75% hit; RW-2 FAIL 75% hit; RW-3 FAIL 65% hit; RW-4 FAIL hit.
**Read.** The first form where the waves do not wreck the fit (TRAIN = the control's 0.936; forms 3-4 lost 0.25-0.30), and a depth gradient
consistent on both seeds (unbarred; reported, not claimed): SHALLOW (depth <= 2, held out) +0.021 / +0.026 over the control, DEEP -0.025 /
-0.023, the loss growing with depth (d7 -0.06, d8 -0.14). The waves learned something real at the training depth that does not extend: a
length-generalization failure, the opposite of the BT's purpose. Open (zero-GPU next): which SHALLOW items are gained and which DEEP items
are lost, and whether the gain is known-ness propagation or the breath-varying search the prereg flagged (§2).

## 6. Autopsy of the gains and losses (zero-GPU; `scripts/autopsy_rel_dsl_wave_gains.py`, `docs/artifacts/rel_dsl_wave_gain_autopsy.json`)
Replay of the scorer's exact batching matches the saved per-item grades on all three checkpoints. Vars whose committed pick differs from
the control's, traced breath by breath:
- **SHALLOW gains (11 vars, the same 11 items on both seeds):** the winning factor was READY AT BREATH 0 (all its other vars GIVEN) in
  11/11; picked from breath 0 and held in 9/11 (settled by breath 1); 6/11 are NOT the result factor (a backward solve the role rule misses).
  Neither multi-hop propagation nor trial and error: a ONE-HOP read of "this factor's other members are given".
- **DEEP losses (29 / 31 vars):** never ready at breath 0, never stable, settle late (median breath 8-9), never in the gold set: the pick
  drifts onto a factor that never becomes ready, where the control's result factor would have become ready via DERIVED knowns.
- **Read:** the waves read GIVEN-ness (carried by the flag phase in the anchors, constant across breaths) but not DERIVED known-ness (the
  notebook's known code, bound with a prime stamp that rotates per breath). Hypothesis (not yet tested): the stamp spins the known code
  on the same planes the fixed reader (U_p, kappa) reads, so derived known-ness is out of focus for the score.

## 7. FOCUS check: the projector's wheel is NOT the blur (zero-GPU; `scripts/autopsy_rel_dsl_focus.py`, `docs/artifacts/rel_dsl_focus_check.json`)
Inference-time interventions on WAVE s0 / s1 (scorer's exact batching; AS-TRAINED asserted equal to the saved grades). DEEP (SHALLOW):

| intervention | s0 | s1 |
|---|---|---|
| AS-TRAINED | 0.830 (0.956) | 0.832 (0.961) |
| HOLD0: every stamp = the givens' stamp 0 | 0.830 (0.961) | 0.821 (0.958) |
| HOLD5: every stamp = stamp 5, givens too | 0.821 (0.956) | 0.814 (0.956) |
| NBOFF: notebook removed (no known code, no stamps) | 0.807 (0.945) | 0.805 (0.956) |
| WRITEBACK: a fired var's flag rewritten as known in the anchors | 0.827 (0.958) | 0.823 (0.958) |

1. **The stamp-rotation hypothesis is refuted** (as far as an inference-time null can refute): holding the wheel still changes nothing, and
   re-stamping the givens does not erase the shallow gains. The given-reading skill rides on the anchors' flag phase, not on the stamps.
2. **The notebook is read, weakly:** removing it costs ~0.025 DEEP on both seeds.
3. **Writing derived facts back as givens at inference does not transfer the one-hop skill** (weights never trained with it: a weak null).
**Read:** derived known-ness is not out of focus; it is barely learned. The training set (47 structures, depth <= 2) is almost fully solvable
from givens in one hop, so nothing presses the waves to read derived facts. That is a pressure / representability problem, not optics.
`RD_WRITEBACK` stays in the engine as an off-by-default switch (training forms never set it).

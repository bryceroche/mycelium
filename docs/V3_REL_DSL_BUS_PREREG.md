# V3 rel-DSL form 4: THE BUS-HONEST BREATH (pinned 2026-12-13, before any run; Bryce's word given)

## 1. Why
The READY bus autopsy (`docs/V3_REL_DSL_READY_PREREG.md` §5): the as-built factor->var read recovered nothing (coherence 0.053-0.057,
random floor 0.055; the honest bundle 1.00). Cause: a plane-mixing unitary U_f sat between the per-plane role bind and its conjugate
unbind, and unit() per plane discarded the bundle's magnitude (-40%). Forms 1-3 reasoned over a dead bus.

## 2. The form (`RD_FORM=BUS`, `scripts/run_rel_dsl_pure.py::bus_breath`); ONE change vs READY
Everything else is READY verbatim (prism, notebook + prime stamps, role + readiness code terms, replaced state, loss, data, steps).
- bundle at the factor: m_f = sum_r rho_r * t_v (magnitude kept; no per-plane unit)
- message f->v: conj(rho_rv) * (m_f - rho_rv * t_v) * a_f = the OTHER members, relative-role bound, in the factor's anchor frame
  (exclude-self; conjugate unbind directly after the bundle, no unitary in between)
- var: z_v = anchor_v * notebook_v * U_v(rms(sum_f msg)) (RMS per var: relative magnitudes kept); U_f is removed (17,153 params)
- score: Re< U_p(msg(f->v)), kappa >/P (+ role + ready code terms), pulled back exactly through kappa' = U_p^H kappa
- NOT included, stated: the codebook snap. The only frozen codebooks are kappa and the stamps; snapping a var packet to a codebook of
  learned var states would be learned content scored against learned content (the PURE BT ruling). The snap waits for a frozen
  codebook it can honestly snap to; this form tests the bus order alone.
- Witnesses (CPU, init, before firing): pulled-back score = direct per-pair score (max |d| 1.2e-7); state = direct (1.2e-6); honest read
  recovers the packet (normalized coherence 1.41 vs floor 0.06); loss finite; dead grads only rho2/rb2 (no sub ops in the data).

## 3. Arms
BUS s0, BUS s1. The no-waves control is the banked READYNW s0 (with the content score zeroed the BUS forward's logits equal READYNW's:
the state no longer reaches the score). Trivial result plan DEEP 0.855; NOTEBOOK BT 0.9534 / 0.9858.

## 4. Bars (`scripts/eval_rel_dsl_bus_verdict.py`)
- **RB-1 THE WAVES NO LONGER HURT:** DEEP vs READYNW (0.855): CARRY iff both seeds >= 0.875; HURT iff either seed <= 0.835; else EQUIVALENT.
- **RB-2 FIT:** TRAIN >= 0.936 (the trivial plan's TRAIN) on both seeds.
- **RB-3 NOT BREATHING BACKWARDS:** per-var accuracy (TRAIN batch) breath 9 >= breath 0 - 0.005, both seeds. (The old "+0.02 wake"
  bar is unreachable when breath 0 already sits at 0.99: the representability law.)
- **RB-4 BEATS THE TRIVIAL PLAN:** DEEP >= 0.905 on both seeds.
- **RB-5 PARITY:** mean DEEP >= 0.9496.
- **PREDICTIONS:** RB-1 EQUIVALENT 40% / CARRY 30% / HURT 30%; RB-2 PASS 50%; RB-3 PASS 45%; RB-4 PASS 20%; RB-5 PASS 10%.
  Why modest: the bus fix restores the channel, not the content. The hard 24% need dataflow (which non-result factor determines v),
  and nothing in this form names it except what the waves can carry over 10 breaths.

## 5. Verdict (2026-12-13 13:31; chain `rdb`; `docs/artifacts/rel_dsl_bus_verdict.json`)
**RB-1 HURT (-0.426), RB-2 FAIL, RB-3 FAIL, RB-4 FAIL, RB-5 FAIL.** BUS s0 / s1: TRAIN 0.681 / 0.681, DEEP 0.429 / 0.471; result pick 0.768;
per-var b0 0.997 / 0.994 -> b9 0.945 / 0.945. Indistinguishable from READY: the bus order was a real bug but not the binding constraint.
Predictions: RB-1 HURT 30% hit; RB-2 FAIL 50% hit; RB-3 FAIL 55% hit; RB-4/5 FAIL hit.

## 6. Autopsy: the readout, not the bus (zero-GPU; `scripts/autopsy_rel_dsl_plans.py`, `scripts/autopsy_rel_dsl_commit.py`;
`docs/artifacts/rel_dsl_plan_autopsy.json`, `rel_dsl_commit_autopsy.json`)
1. **The per-var gold sets are exact for execution:** a plan with every pick in `ok` always executes; never otherwise (0 exceptions).
2. **Every arm peaks EARLY and decays; the pinned readout reads breath 9.** Problem execution per breath (TRAIN / DEEP):
   READY s0 b1 1.000 / b3 0.789 -> b9 0.638 / 0.474; BUS s0 b1 1.000 / 0.699 -> 0.681 / 0.429; READYNW (no waves) b1 1.000 / b3 0.914
   -> 0.936 / 0.855. Already-solved vars keep being re-scored; once their own descendants are known a non-gold factor looks "ready"
   (circular readiness), the pick switches, and the plan acquires a cycle. The waves hurt at EVERY breath (NW is above both forms at each).
3. **COMMIT-AT-FIRE readout (a var's pick frozen at the breath the notebook fires it; the forward's own fire rule):** 1.000 on every split
   for READY s0/s1, BUS s0/s1 AND READYNW s0. Controls: untrained weights 0.809 TRAIN / 0.361 DEEP; uniformly random picks 0.872 / 0.434.
   **Read: with the solver's readiness certificate and commit-at-fire, the rel-DSL is solved by forward chaining. The waves are not needed
   (no-waves = 1.000) and the learned part is only "prefer a ready factor".** The pinned caveat (§1 of the READY prereg: the readiness
   certificate is the solver's) made concrete: this rung, so posed, is a clean CSP, and the June law holds (on clean CSPs symbolic
   search dominates; neural-guided clean-CSP search CLOSED).
4. Consequence for the ladder: the rel-DSL with a readiness certificate cannot test the waves; a rung that does must withhold something
   the executor cannot certify (the structure itself, i.e. the parse side), which the bookend ruling routes through a front bookend.

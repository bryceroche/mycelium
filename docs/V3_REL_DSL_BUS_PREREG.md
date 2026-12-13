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

# REL-DSL weave probes: red-black state schedule + retraction (truth maintenance) -- PINNED 2026-12-14 before any read (zero-GPU)

Bryce's word (12-14, "word given for your choice"), from the alternation-vs-weave brainstorm.

## Correction before the pin: the commit-parity probe is withdrawn unrun
Proposed in conversation: let only half the vars COMMIT on even breaths, the other half on odd. It cannot touch the deadlocks it was aimed
at: a form-8 deadlock is two stuck vars each claiming a factor whose missing member is the other; neither is ever ready, so no two commits
ever collide and there is nothing to stagger. The symmetry lives in the CLAIMS, which the wave state decides. The probe moves there.

## Part A: red-black STATE schedule (`SCHED=sync|rb RD_NB=n scripts/audit_rel_dsl_parity.py FORM seeds`; inference only)
rb: breath 0 updates every var; afterwards var v takes its new state only when (v + b) % 2 == 0, else keeps the previous one (BP's
checkerboard schedule). Commit rule unchanged. Arms: EDGE s0/s1 (form 8: role-prior 2-cycles, ~60% of its stuck vars) and NOBIAS s0-s3
(control: its tail is budget, not deadlock), x {sync, rb} x NB {10, 20}; TRAIN and DEEP.
Witness (read before this pin): sync EDGE s0 NB 10 reproduces DEEP 0.8887 / stuck 466 (banked 0.889 / 466).
- **PW (VOID if broken):** sync NB 10 reproduces the banked DEEP within 0.001 (EDGE 0.889 / 0.878; NOBIAS 0.933 / 0.918 / 0.966 / 0.944).
- **PA-1 RB BREAKS THE EDGE DEADLOCKS:** EDGE at NB 20: rb DEEP >= sync DEEP + 0.020 on both seeds. Prediction 30%.
- **PA-2 (descriptive):** rb at NB 20 vs sync at NB 10 (about equal state updates per var); NOBIAS under rb (does it cost the control?).

## Part B: retraction witness (`scripts/audit_rel_dsl_retraction.py`; symbolic, MID + DEEP, REWIRE and OP corruptions)
STREAM the corrupted graph with justifications -> RETRACT the bad factor's dependents only -> RESUME with the gold factor restored.
DIAGNOSIS without the oracle: in the CHECKSUM arm's conflicts, which single-factor retractions inside the core leave the graph consistent.
- **RW (VOID if broken; logic):** W1 every kept value equals gold; W2 the resumed state equals the from-scratch gold state; W3 the bad
  factor is always among the consistent diagnoses.
- **RT-1 (descriptive):** the share of the corrupted stream's derived values kept; collateral (un-committed values that happened to be right).
- **RT-2 DIAGNOSIS IS SHARP:** DEEP: the share of conflicts with exactly ONE consistent single-factor retraction >= 0.50. Prediction 35%
  (retracting almost any upstream factor of the checksum makes it unreachable, which is "consistent" by stalling).
Scope: gold graphs of one synthetic rung; the oracle names the bad factor in RW / RT-1; RT-2 is the oracle-free read.

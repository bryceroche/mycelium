# REL-DSL: corruption + redundancy, and the fixed-point stall detector (zero-GPU) -- PINNED 2026-12-14 before any read

Bryce's word (12-14, "word given for your choice"), from the GAC / domain-expansion brainstorm: a factor graph built from English will
sometimes be WRONG (a mis-wired edge) or INCOMPLETE (a missing step). Two alarms, two moves: a WIPEOUT (contradiction) = something wrong
is in the graph -> retract / re-wire via the conflict core; a STALL = something is missing -> expand. Before any Step-1 code: on gold
rel-DSL graphs, how often does each corruption raise which alarm, what does ONE redundant constraint buy, and can a stall be told apart
from slow progress by the engine's own state?

## Feasibility (structure only, read before this pin)
Every MID / DEEP item is just-determined (#rel factors == #derived vars, 4040 / 4040): no spare constraint at baseline. Generic units are
low-information here: unit null space trivial on 10.3% (MID) / 13.1% (DEEP), mean free dims 1.45 / 1.30. Witness: uncorrupted gold
graphs propagate to gold with no violation 4040 / 4040; gold graphs balance under their drawn units 4040 / 4040.

## Part A: corruption (`scripts/audit_rel_dsl_corruption.py`; symbolic, no network; MID 3052 + DEEP 988, one corruption per kind per item)
Kinds DROP / REWIRE / OP; arms NONE / CHECKSUM (one extra given: a random non-query derived var at its gold value) / UNIT (generic
dimensions from the gold graph's null space; an unbalanced corrupted factor = WIPEOUT). Outcomes WIPEOUT / STALL / SILENT / BENIGN
(definitions in the script). "Harmful" = not BENIGN. Bars on DEEP; MID reported.
- **WA (VOID if broken):** DROP is never SILENT or WIPEOUT (removing a constraint cannot make a wrong value); every conflict core contains
  the corrupted factor (all gold factors hold at the gold values). Both are logic; a miss is a bug.
- **RA-1 SILENT AT BASELINE:** under NONE, SILENT / harmful >= 0.50 for both REWIRE and OP. Prediction 65%.
- **RA-2 ONE CHECKSUM HALVES IT:** under CHECKSUM, SILENT / harmful <= 0.5 x its NONE value, for both REWIRE and OP. Prediction 50%.
- **RA-3 UNITS CATCH IT:** under UNIT, SILENT / harmful <= 0.20 for both REWIRE and OP. Prediction 40%.
- **RA-4 THE CORE IS LOCAL:** mean conflict-core size <= 0.5 of the item's rel factors (all wipeouts with a core, NONE + CHECKSUM). 60%.

## Part B: the fixed-point read (`RD_NB=40 scripts/audit_rel_dsl_fixedpoint.py S 0,1,2,3`, S = 16 and 24)
NOBIAS s0-s3 run 40 breaths holding the NB-S band schedule (clamped at S); prime stamps depend only on the breath index, so breaths 1..S
reproduce the NB-S run. Per item per breath: stuck count + the state delta of its stuck vars. SHALLOW, MID, DEEP.
- **WB (VOID if broken):** breaths 1..S of the extended run give the NB-S autopsy's stuck_by_breath exactly (SHALLOW and DEEP, all seeds,
  docs/artifacts/rel_dsl_stuck_NOBIAS_NB{16,24}.json).
- **RB-1 (decides the s3 question; prediction, no bar):** the s3 SHALLOW item flat at breaths 13-16 under S = 16 resolves within 40
  breaths on its OWN schedule (i.e. "more breaths", not "the stretched schedule"). Prediction 50%.
- **RB-2 THE STATE SEPARATES STALL FROM SLOW:** an EPISODE = per (S, seed, split, item), the first breath b >= ceil(2S/3) (bands settled)
  at which the item has stuck vars and its stuck count has not changed over breaths b-3..b. Label LATER if the stuck count falls after b
  (by breath 40), else STUCK40. If both classes have >= 5 episodes: AUC of the delta at b (larger = LATER) >= 0.90. Otherwise the bar
  reads INSUFFICIENT (no claim either way). Prediction 55% (PASS), 30% INSUFFICIENT.
- **RB-3 (descriptive):** items stuck at breath 40: final delta relative to their first-breath delta (a settling state = a fixed point).
Scope: gold graphs of one synthetic rung; units are generic and generous; one checksum is one kind of redundancy. These numbers set the
Step-1 interface requirement; they say nothing yet about English.

## Verdict (2026-12-14 21:39, chain rdr @ 654bff62; `scripts/eval_rel_dsl_redundancy_verdict.py`)
BARS: WA PASS · RA-1 FAIL · RA-2 FAIL · RA-3 FAIL · RA-4 PASS · WB PASS · RB-1 (prediction) held · RB-2 INSUFFICIENT.
- **WA:** gold propagates 4040/4040; DROP never SILENT or WIPEOUT (0 wrong); every conflict core contains the corrupted factor (0 / 4480 missed).
- **SILENT / harmful, DEEP (MID in brackets):**

  | kind | NONE | CHECKSUM | UNIT |
  |---|---|---|---|
  | DROP | 0 (0) | 0 (0) | 0 (0) |
  | REWIRE | 0.462 (0.470) | 0.278 (0.293) | 0.325 (0.274) |
  | OP | 1.000 (0.994) | 0.573 (0.566) | 0.377 (0.334) |

- **RA-1 FAIL (REWIRE side):** OP is silent every time, but REWIRE is silent only 0.462 < 0.50. A rewire usually breaks the system
  by itself (WIPEOUT 248 or STALL 184 out of 803 harmful). An op swap never does: the graph stays just-determined, so it always
  propagates to a wrong answer.
- **RA-2 FAIL:** one checksum cuts the silent share to 0.60 of baseline for REWIRE and 0.57 for OP. The bar was 0.5×.
- **RA-3 FAIL:** units leave 0.33 / 0.38 silent. The bar was 0.20. Units beat the checksum on OP (0.377 vs 0.573) but not on DEEP REWIRE.
  Dimensionless-only items are 13% of DEEP.
- **RA-4 PASS:** mean core = 0.459 of an item's rel factors (MID 0.483).
- **WB PASS:** breaths 1..S reproduce the NB-16 / NB-24 autopsies exactly.
- **RB-1 held:** the s3 SHALLOW item flat at 13-16 resolves on its own S16 schedule at breath 23. The cause is "more breaths", not
  the stretched schedule.
- **RB-2 INSUFFICIENT:** 179 LATER episodes, 0 STUCK40. Every item on every seed, split and S resolves by breath 33: no item stays
  stuck through breath 40. Median delta at the episode breath is 1.39.
- **RB-3:** empty (nothing stuck at 40).
- **Oscillation check (descriptive, added after the read):** on flat windows (stuck count unchanged over 4 breaths), the signs of the 3
  delta steps alternate in 232 / 952 cases (S16) and 223 / 943 (S24). Chance is 0.25. They fall monotonically in 0.15 (chance 0.125).
  This is no 2-cycle signature. The state keeps moving at about the same magnitude through a plateau: a plateau is a slow approach,
  not a limit cycle.
- **Reading:** a single redundancy channel is not enough to make errors loud. The best single channel leaves about 1/3 of harmful
  corruptions silent. The Step-1 interface requirement is at least two independent channels (checksum + units, or more), to be measured
  stacked before any claim. Conflict cores are local (under half the graph), so retraction has a small search space.

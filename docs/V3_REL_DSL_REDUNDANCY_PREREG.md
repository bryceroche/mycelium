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

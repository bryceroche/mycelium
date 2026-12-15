# REL-DSL: does the tail close? NOBIAS at 20 / 24 breaths (zero-GPU) -- PINNED 2026-12-14 before any read

## 1. Question
At NB 16 the residue is 8-9 DEEP items per seed, all stuck vars (0 wrong commits), with the stuck count still falling at the last breath,
plus one flat 4-var fixed point (s3 SHALLOW). Read the same four checkpoints (NOBIAS s0-s3; trained at NB 10, no retraining) at NB 20 and
24: does the tail close, does it hit a floor, and does anything that was right go wrong (drift)? (Bryce's word, 12-14 whiteboard item 1.)

## 2. Reads (`RD_NB=n scripts/score_rel_dsl_breaths.py NOBIAS 0,1,2,3`, ordered + shuffled; `RD_NB=n scripts/autopsy_rel_dsl_stuck.py
NOBIAS 0,1,2,3` for stuck_by_breath and SHALLOW). The comparator (TGNOTEBOOK s0/s1) is read at 20 / 24 UNBARRED, for the table only.

## 3. Bars (`scripts/eval_rel_dsl_nb24_verdict.py`; all four seeds)
- **GUARD (VOID if broken):** at NB 20 and 24, each seed's TRAIN and DEEP ordered vs shuffled within 0.005.
- **RX-1 NO DRIFT:** per seed, DEEP@20 >= DEEP@16 - 0.005 and DEEP@24 >= DEEP@20 - 0.005; TRAIN@24 >= 0.98; SHALLOW@24 >= SHALLOW@16 - 0.005.
- **RX-2 THE TAIL CLOSES:** mean DEEP@24 over the four seeds >= 0.995 (<= ~5 items per seed).
- **RX-3 (descriptive, no bar):** each DEEP item still failing at 24 is FLAT (its stuck-var count unchanged over breaths 21-24 = a fixed
  point, a deadlock floor) or FALLING (still budget).
- **PREDICTIONS:** GUARD 95%; RX-1 85%; RX-2 55%.
- Scope: inference-only extrapolation of NB-10-trained weights on one rung; training at NB 16+ is a separate (GPU) form, not this one.

## 4. VERDICT (2026-12-14 17:28; `scripts/eval_rel_dsl_nb24_verdict.py`): GUARD + RX-1 + RX-2 ALL PASS
| seed | DEEP@16 | DEEP@20 | DEEP@24 | TRAIN@24 | SHALLOW 16 -> 24 | RX-3 fails @24 |
|---|---|---|---|---|---|---|
| s0 | 0.9899 | 0.9970 | 0.9990 | 1.000 | 1.000 -> 1.000 | 1 flat (d6) |
| s1 | 0.9929 | 0.9990 | 1.0000 | 1.000 | 1.000 -> 1.000 | 0 |
| s2 | 0.9919 | 1.0000 | 1.0000 | 1.000 | 1.000 -> 1.000 | 0 |
| s3 | 0.9909 | 0.9960 | 1.0000 | 1.000 | 0.9974 -> 1.000 | 0 |
Mean DEEP@24 0.9998 (3952 / 3953 seed-items, shuffled identical). Monotone on every seed: no drift (the first measurement of drift).
Comparator (UNBARRED, TGNOTEBOOK s0 / s1): NB 20 0.9524 / 0.9555; NB 24 0.9312 / 0.9170 -- it DEGRADES past 16 (mean 0.9686 -> 0.9539
-> 0.9241), d8 0.64 at 24. Same budget, opposite directions: the wave engine converges, the attention notebook drifts.
Readings:
- The NB-16 "flat" s3 SHALLOW item (4 vars stuck breaths 13-16) RESOLVED by 24: four flat breaths are not a deadlock proof. RX-3's
  window is a heuristic; s0's one remaining d6 item is flat at 21-24 and may be the same kind. A stall detector needs a longer window or a
  real fixed-point test (state unchanged), not a count.
- Scope: inference-only extrapolation of NB-10-trained weights, one rung (rel-DSL depth2 cov 0.03125). The rel-DSL row is closed.

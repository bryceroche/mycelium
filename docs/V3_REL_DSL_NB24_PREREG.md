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

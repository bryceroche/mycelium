# Prism pairs + temperature headroom over the fine head (zero-GPU read; pinned 12-16, before the probabilities exist)

**Why:** F2 pinned "READ PASS: pair messages enter over the fine weave next." The headroom corollary says to measure the room
first. The same read also measures the relay's parked candidate (a Juliet vote temperature), because both come from the same
banked probabilities.

**Source:** F2 re-run with W1_DUMP=1 (scripts/chain_prism_f2_dump.sh, seeds 5 and 6). It is a reproduction: its per-pass ANS
must equal the banked F2 verdict to within 0.002, or the dump isn't the banked reader and this read is void.

## The read (scripts/audit_fine_pairs.py; sklearn LogisticRegression as the instrument only)
A stacker per arm is fit on TRAIN mentions using the out-of-fold fine probabilities (honest: no train mention sees its own
label). It is scored on test from the full-fit probabilities. Juliet then scores states by the stacker's fine log-probabilities.
The stacker is a LogisticRegression with C = 0.1, fixed for every arm and pinned before reading.
Arms, at pass 1 and pass 3:
- **STACK0:** log p_m alone (283). This is the control for stacking itself; every pair arm is compared with it.
- **REAL:** + partner block. For each other mention j of the problem, add j's predicted fine distribution into a left or right
  slot (by text order); 2 x 283. Buildable: this is what a pair message would carry.
- **ORACLE:** the same block with partners' GOLD fine colours (one-hot). This is the ceiling of first-order partner evidence and
  is not buildable.
- **TEMP:** no stacker. Juliet's vote over the reader's raw probabilities with score / tau, tau in {0.5, 0.75, 1, 1.5, 2, 3}.
  The ANS argmax doesn't depend on tau, so the dial only moves the written-back marginal. tau is therefore read through its
  marginal: per-mention fine accuracy of the vote marginal, with tau chosen on TRAIN OOF (never test), and the test value reported
  at that tau.
- **The fire rule (pinned now):**
  - **PAIRS GO:** REAL - STACK0 >= +0.020 ANS at pass 1 on both seeds. A GPU pair-message form is pinned next, with its own bar
    over F2.
  - **DIM PARTNERS:** REAL - STACK0 < +0.010 on both seeds, while ORACLE - STACK0 >= +0.040 on both. The room exists, but
    partners' predictions are too dim to carry it. Smoothing (temperature, coarse+fine write-back) goes first.
  - **NO ROOM:** ORACLE - STACK0 < +0.020 on both seeds. First-order pair messages close at this granularity. Next: the two-level
    score and the temperature.
  - **Anything else:** mixed. Report it and decide by the gut, labelled as such.
- **Descriptive:** fine accuracy and coarse accuracy for every arm; the chosen tau and its test marginal accuracy; the relay's
  hunch that fine votes are "spiky" (the mean max-weight of Juliet's vote, fine vs the coarse W1 reading, if available).

## VERDICT (12-16): MIXED by the pinned rule. PAIRS GO fails clearly; DIM PARTNERS misses by 0.002 on seed 6; temperature closed
The reproduction check passed: the dump reproduces every banked F2 ANS exactly (both seeds, all three passes).
| seed, pass | reader ANS | STACK0 | REAL - STACK0 | ORACLE - STACK0 | tau (train) | test marginal r2 at tau / at 1 |
|---|---|---|---|---|---|---|
| 5, 1 | 0.1316 | 0.1214 | +0.0085 | +0.0427 | 0.5 | 0.3225 / 0.3242 |
| 5, 3 | 0.1385 | 0.1385 | -0.0051 | +0.0308 | 1.0 | 0.3407 / 0.3407 |
| 6, 1 | 0.1385 | 0.1350 | -0.0051 | +0.0376 | 0.75 | 0.3335 / 0.3341 |
| 6, 3 | 0.1641 | 0.1504 | +0.0068 | +0.0239 | 1.0 | 0.3445 / 0.3445 |
- **The fire rule:**
  - PAIRS GO fails: REAL adds +0.0085 and -0.0051 at pass 1.
  - DIM PARTNERS: REAL is under +0.010 on both seeds, but ORACLE reaches +0.040 only on seed 5 (seed 6 +0.0376).
  - NO ROOM fails: ORACLE is at least +0.024 everywhere.
  - So the result is mixed, decided by the gut below.
- **Partners' predicted fine roles carry nothing the stacker can use** (pass-1 mean +0.002). Their true roles are worth +0.04 at
  pass 1 and +0.024 to +0.031 at pass 3. The room is real; the partners' predictions (0.35 accurate) are too dim to carry it.
- **Temperature: closed.** Train OOF picks tau <= 1 every time: sharper at pass 1 (0.5 / 0.75), 1.0 at pass 3. The test marginal
  moves by at most -0.002. The relay's "spiky fine votes" hunch is not supported: the argmax state's mean vote weight is only
  0.16 at pass 1 and 0.26 at pass 3, and the train data prefers sharper votes, not smoother ones.
- **Instrument caveat:** the stacker itself costs ANS against the raw reader on 3 of 4 reads (up to -0.014, seed 6 pass 3). All
  arm comparisons are against STACK0, which carries the same cost.
- **Claude's gut (the mixed clause; labelled):** the bottleneck is per-mention brightness. First-order message passing over 0.35
  predictions has nothing to pass, and the weave already absorbs what a partner's prediction carries (REAL is about zero at
  pass 3). Next: brighten the reader. The P=3072 stacked-bowls shape owes a C and convergence probe under the texture rule, and
  the L-BFGS fitter makes that cheap. Pair messages are parked, not closed: they come back when per-mention accuracy rises,
  because the oracle room is there.

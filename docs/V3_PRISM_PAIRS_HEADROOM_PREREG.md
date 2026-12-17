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

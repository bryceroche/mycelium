# Prism F2: the fine-role head under the weave (pinned 12-16, before any F2 run)

**What follows from W1 (pinned there):** WEAVE FAIL with BRIDGE PASS sends the fine-role head next. Juliet's states are written in
FINE colours (round 2, 282 classes), but she has been scored with coarse evidence (round 1: the log-probability of each state
colour's parent). Two states that differ only in fine colour, which is how the answer value differs, have been tied.

**Claude's gut (the gut ruling; labelled as Claude's):** the fine head lifts pass-1 ANS by breaking those ties, even though the fine
head's own accuracy will be lower than the coarse head's. The reason: ANS depends on picking the right STATE, and many wrong states
share every coarse role with the right one. Bryce's gut ("weave, weave, weave") carries over unchanged as the loop around it.

**Theory lines served:** the Tree's coarse-to-fine levels (the reader now speaks the finest level Juliet knows); the alternation
ruling (unchanged weave); the bridge rule (soft marginals only).

## The form (scripts/run_prism_w1.py, W1_HEAD=fine)
- **The same reader:** frozen-tile phases P=1024, the three lanes plus the notebook lane, one L2 linear map, and the L-BFGS fitter
  (Amendment L, witnessed).
- **Output: round-2 colours** (283 = 282 + Juliet's unmapped colour, which never occurs in train).
- **Fixture fact (found at the smoke, before any run):** 28 of 2,140 test mentions (1.3%) carry a fine colour never seen in train
  (coded 282). The fine head cannot name them; their coarse role is still scored through the summed parent probabilities.
- **C:** chosen once, before pass 1, by train-only GroupKFold(5) CV of fine accuracy over the grid {0.0003, 0.001, 0.003}, then held
  fixed for all passes. This is the f0f procedure; the coarse head's C was set the same way in prior runs.
- **Juliet:** a state's score = sum_i log p_i(fine colour_i). The vote marginal over fine colours is written back as the notebook
  lane (frozen fine-class codes). Three passes, with the same cross-fit and warm-start rules as W1.
- **Comparator:** the banked coarse W1L runs (docs/artifacts/prism_w1l_ps5/6.json), on the SAME phase seeds 5 and 6, so the
  features are identical and only the head differs.

## Bars (test; ANS on the 585 Juliet problems; the number law)
- **F2-READ:** fine pass-1 ANS - coarse pass-1 ANS >= +0.020 on both seeds. Prediction 45%.
- **F2-LOOM:** fine pass-3 ANS - coarse pass-3 ANS >= +0.020 on both seeds. Prediction 40%.
- **Descriptive, per pass:**
  - fine accuracy;
  - coarse accuracy read through the fine head (fine probabilities summed per parent);
  - joint coarse accuracy;
  - the weave gain (pass 3 - pass 1), for comparison with W1's +0.0205 / +0.0171.

## What follows
- **READ PASS:** fine evidence is what Juliet was missing. Pair messages enter over the fine weave next.
- **READ FAIL, LOOM PASS:** the fine head needs the loom. Same next step.
- **Both FAIL:** fine evidence is too weak per mention at this size. Next: a two-level score (coarse + fine log-probabilities, the
  Tree's backoff form), then pair messages.
- **Pinned before the run (from the relay's hunch):** if the weave gain again lands almost entirely at pass 2, the loop is a 2-pass
  handshake. That is descriptive only. It neither rescues nor sinks a bar, and it sends the pair messages next for the loop's
  depth.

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

## VERDICT (12-16): F2-READ PASS (+0.0273 / +0.0257); F2-LOOM FAIL as pinned (seed 5 +0.0137, seed 6 +0.0342)
| seed | head | ANS, passes 1 / 2 / 3 | r1_all, passes 1 / 2 / 3 | fine r2_all, passes 1 / 3 | joint r1, passes 1 / 3 |
|---|---|---|---|---|---|
| 5 | coarse (W1L) | 0.1043 / 0.1231 / 0.1248 | 0.4813 / 0.4939 / 0.4944 | - | 0.4720 / 0.4791 |
| 5 | **fine** | **0.1316** / 0.1436 / 0.1385 | 0.4864 / 0.4963 / 0.4972 | 0.3500 / 0.3542 | 0.4522 / 0.4731 |
| 6 | coarse (W1L) | 0.1128 / 0.1282 / 0.1299 | 0.4818 / 0.4986 / 0.4967 | - | 0.4725 / 0.4758 |
| 6 | **fine** | **0.1385** / 0.1590 / 0.1641 | 0.4827 / 0.5042 / 0.5061 | 0.3472 / 0.3710 | 0.4610 / 0.4890 |
- **F2-READ PASS:** fine pass 1 - coarse pass 1 = +0.0273 / +0.0257, both >= +0.020 (prediction 45%). Fine evidence is what Juliet's
  state choice was missing.
- **F2-LOOM FAIL:** fine pass 3 - coarse pass 3 = +0.0137 / +0.0342; seed 5 falls short (prediction 40%). The bar does not bend.
- **Descriptive:**
  - Fine test accuracy is 0.347-0.371, against NB-LOCAL's r2 0.3047.
  - Coarse accuracy read through the fine head loses nothing against the coarse head (+0.001 to +0.010), where the NB cache lost
    0.028.
  - The weave gain under the fine head is inconsistent: +0.007 (seed 5; pass 3 fell below pass 2) and +0.026 (seed 6). The 2-pass
    handshake reading pinned above is therefore not supported cleanly on seed 6, where pass 3 still added +0.005. The loop's
    depth stays an open question.
  - Juliet's joint coarse accuracy drops at pass 1 under the fine head (-0.020 / -0.012), yet ANS rises; the weave repairs most of
    the drop by pass 3. This is consistent with the tie-breaking reading.
  - Best single read in the Prism line: seed 6 pass 3, ANS 0.1641, r1 0.506. One seed, so descriptive only.
- **What follows (pinned above, READ PASS):** pair messages enter over the fine weave. The W1-W hunch's "two-level score" stays
  a candidate. A Juliet temperature chosen on train OOF answers stays a candidate too; never chosen on test.

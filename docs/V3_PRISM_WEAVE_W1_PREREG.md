# Prism Weave W1 — weave, weave, weave (pinned 12-16, before any W1 run)

**Bryce's gut (12-16): "weave, weave, weave."** **Claude's gut (the gut ruling, 12-16; labelled as Claude's): weave before the
fine-role head.** Reason: the pair-headroom read showed that partners' true roles are worth +0.061 (prism_pair_headroom.json), and
Juliet's consistent states carry exactly that: each mention's role in the light of every other mention, under one consistent
expression. The fine-role head refines the same per-mention evidence, so it goes second.

**Evidence that the bridge now carries light (descriptive, prism_f0f_juliet.json):** on the Form 0f reader, Juliet ANS 0.1145 vs
the NB cache 0.0667. Joint decoding is +0.008 over per-mention (noise) where the cache's was -0.006. The bracket is 0.47 readable vs
0.93 consistent.

**Theory lines served:** THE ALTERNATION RULING (each breath proposes; the solver certifies and writes back what is now known; the
next breath reads it); the bridge rule (soft evidence only biases: the lane is a soft marginal, never a prune); the soft notebook
(sum p(class) * atom code, BT5's form) as the write-back.

## The loom (scripts/run_prism_w1.py)
- **Pass 1** = the Form 0f reader: frozen-tile phases P=1024, window | number features | own-sentence lanes, one L2 linear map
  (C=0.001) to round 1, fit to convergence (Amendment A's rule).
- **Juliet** decodes each problem with label states (2,273 train / 585 test). A state's score = sum_i log p_i(round-1 parent of its
  round-2 color); the vote over states (weights exp(score - max)) gives each mention a round-1 marginal M.
- **Write-back:** a fourth lane = RMS-normalised (M @ frozen round-1 class codes) (2P reals). Zero for problems without Juliet
  states. The reader reads again (the same single linear map form, now over four lanes). **Three passes.**
- **Cross-fit (the Form 0e lesson):**
  - Train-time lanes come from out-of-fold posteriors (GroupKFold(5) by problem; no problem straddles a fold, asserted).
  - Fold fits warm-start only from the same fold's previous-pass fit, so a fit never starts from one that saw its held-out fold.
  - Full fits (which give the test posteriors) warm-start from the previous pass's full fit.

## Witnesses
- **Smoke (CPU, P=16, 2 passes, 400 steps): PASS** (runs end to end; 2,858 Juliet problems; fold assertion holds).
- **W1-W (GPU, the run's settings, train only): PASS** (docs/artifacts/prism_w1_warm_witness.json). A warm fold fit started from a
  nearby optimum vs a cold fit of the same fold: objectives 1.57742 vs 1.57748, held-out agreement 0.9994. Speed-up is small (16,200
  vs 20,000 steps; the strict stopping rule dominates), so a seed costs about 5 h. The witnessed rule is kept rather than loosened
  without a new witness.
- Convergence sizing (descriptive, prism_f0f_convergence.json): the cold fit is within 0.0016 of the optimum at step 10000 and
  0.0007 at step 12000.

## Runs
- Fresh phase seeds 5 and 6 (seeds 1-4 spent). GPU, one chain.

## Bars (test; the number law; ANS on the 585 Juliet problems, SE about 0.013)
- **W1-BRIDGE (confirms the descriptive read):** pass-1 ANS >= 0.0986 (NB-LOCAL's ANS 0.0786 + 0.020) on both seeds.
  Prediction 75%.
- **W1-WEAVE (the question):** pass-3 ANS - pass-1 ANS >= +0.020 on both seeds. Prediction 35%.
- **W1-ROLE (descriptive):** per pass, round-1 accuracy (all test mentions; Juliet mentions), joint decoding, OOF train accuracy.

## What follows
- **WEAVE PASS:** the loom is the rhythm. The fine-role head and pair messages enter as threads over it, each with its own ANS bar.
- **WEAVE FAIL, BRIDGE PASS:** the marginals do not carry partner evidence the reader can use as a lane. Next: the fine-role head
  first (Juliet scoring fine roles), then the weave re-tried over it.
- **BRIDGE FAIL:** the 0.1145 read was exploration-seed luck; census the seed spread.

## Amendment L (12-16, perf; Bryce: "kill this run and implement the perf gains"): the fit rule becomes L-BFGS. Bars unchanged.
- **Stopped run (Adam rule):** seed 5 pass 1 only. ANS 0.1060, r1_all 0.4808, joint 0.4731, OOF 0.4653; 7,822 s for the pass, three
  of six fits at the 20,000-step cap. Kept as a descriptive read. Seeing it does not move a bar: both bars compare the run's own
  passes, and pass 1 is not a tuning input.
- **New rule:** scripts/prism_lbfgs.py. L-BFGS (m=10, Armijo backtracking) on the GPU, with the loss and gradient written out by
  hand, one problem at a time. Classes absent from a fit's training rows leave its softmax (sklearn's form; they otherwise drift
  to -inf and stall the solve). It stops at the float32 floor: relative change < 1e-9 for 5 iterations.
- **Perf findings (descriptive):**
  - Eval cost: unpadded shapes run 0.2-0.7 TFLOP/s. The A.T @ B layout runs at 5-11 TFLOP/s, so the forward pass uses a stored
    transpose.
  - One problem at a time is 9 ms/eval vs 65 ms for a six-problem batch; batching lost (154 s vs ~45 s).
  - Preconditioning: the Boehning preconditioner reaches a lower objective but runs 3x slower per fit, so it is off.
  - A lazy-graph ordering bug silently zeroed every curvature pair (the solver ran as preconditioned gradient descent); fixed by
    materialising s and y before W is overwritten. Caught by m=10 and m=30 giving identical objectives.
- **Witness W1-L: PASS** (docs/artifacts/prism_lbfgs_witness.json; the run's settings, phase seed 3, train only).
  - Fold 0: 1.57751 vs sklearn 1.57769, held-out agreement 0.9958.
  - Full: 1.57342 vs sklearn 1.57294, test-row agreement 0.9972.
  - Warm vs cold: every fold within 0.00097.
  - Time: six cold fits 122 s and six warm fits 27 s, against about 7,800 s for the six Adam fits of one pass. About 60x cold,
    about 290x warm.
- **Runs:** phase seeds 5 and 6 under the new rule (TAG PRISM_W1L_*).

## VERDICT (Amendment L runs, 12-16): W1-BRIDGE PASS; W1-WEAVE FAIL as pinned (seed 5 +0.0205, seed 6 +0.0171)
| seed | pass-1 ANS | pass-2 ANS | pass-3 ANS | pass 3 - pass 1 | r1_all, passes 1 / 2 / 3 | OOF r1, passes 1 / 3 |
|---|---|---|---|---|---|---|
| 5 | 0.1043 | 0.1231 | 0.1248 | **+0.0205** | 0.4813 / 0.4939 / 0.4944 | 0.4647 / 0.4771 |
| 6 | 0.1128 | 0.1282 | 0.1299 | **+0.0171** | 0.4818 / 0.4986 / 0.4967 | 0.4661 / 0.4727 |
- **W1-BRIDGE PASS:** pass-1 ANS >= 0.0986 on both seeds (prediction 75%).
- **W1-WEAVE FAIL:** the bar needs >= +0.020 on both seeds, and seed 6 fell short by 0.003 (prediction 35%). The bar does not bend.
- **Descriptive, consistent on both seeds (the twin rule: unbarred reads consistent on both seeds bank directly):**
  - The write-back helps every read: ANS +0.017 / +0.021, r1 +0.013 / +0.015, OOF r1 +0.007 / +0.012.
  - The whole gain arrives at pass 2. Pass 3 adds +0.0017 on both seeds, so the loom saturates after one write-back.
  - The effect is real and about one THE NUMBER in size, not two.
- **What follows (pinned above):** WEAVE FAIL with BRIDGE PASS points to the fine-role head first (Juliet scoring fine roles),
  with the weave re-tried over it. A paired per-problem read (pass 1 vs pass 3 on the same 585 problems) would be a new pinned read,
  not a rescue of this bar.

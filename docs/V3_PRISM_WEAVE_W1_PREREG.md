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

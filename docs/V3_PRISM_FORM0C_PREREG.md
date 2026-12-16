# Prism Form 0c — prior and dropout on the ADD reader (pinned 12-15, before any Form 0c run)

**Why.** Form 0b (docs/V3_PRISM_FORM0B_PREREG.md): unbinding the register passed (+0.141 / +0.134), but the canonical ADD reader
reads 0.337 / 0.325, below the majority class (0.368) and the NB bar (0.4374). Two named suspects:
1. **No class prior.** The frozen-code readout has no bias: every round-2 color starts equal, though one round-1 class covers 37%
   of mentions. (The DLIN map has no bias either, but its free 283 columns can carry one through z's mean direction.)
2. **The word table memorizes.** About 1.08M word phases against about 8,000 train mentions; train EMA 0.025 vs prior 5.625.

**Theory lines served:** "overfit the Tree, regularize the READER" (CORE_THEORIES / constitution §8); the PURE BT definition (a
counted prior is a frozen statistic, not learned content meeting learned content).

## Arms (encoder = ADD, frozen-code readout unless noted; all else exactly as Form 0b)
- **PRIOR:** logits += log p_train(round-2 color). Counted from train mentions with +1 smoothing; fixed, never learned.
- **DROP:** each window word is dropped with probability 0.4 at train only. Bundles are RMS-normalized, so there is no rescale.
- **PRIORDROP:** both.
- **PRIORDROP-DLIN:** both, with the linear readout (measurement control).
- Seeds 0 and 1: 8 runs. LR 1e-2, EMA 0.999 scored, the H3 plateau rule (cap 20000).
- Comparisons are with the banked Form 0b ADD runs on the same seed. The dropout draws consume the batch RNG, so batch order
  differs. That is accepted.

## Witness
- **F0cW (CPU): PASS (12-15).** For all six variant x readout combinations: eval vs forward max |diff| 0.0, no parameter missing a
  gradient, the prior sums to 1. The dropout line lives in the train loop and is checked on the first GPU log (the loss must differ
  from the no-drop trajectory and stay finite).

## Bars (test, round 1; the number law)
- **F0c-READ (the question):** PRIORDROP >= 0.4374 on both seeds. Prediction 35%.
- **F0c-PRIOR:** PRIOR - ADD >= 0.020 on both seeds. Prediction 50%.
- **F0c-DROP:** DROP - ADD >= 0.020 on both seeds. Prediction 55%.
- Descriptive: F0c-WALL (PRIORDROP-DLIN - PRIORDROP), train EMA vs prior, round 2 vs NB 0.3047.

## What follows
- **READ PASS:** Form 0 is closed as a reader. Organs go back one at a time (pairs / M family first), each with its own bar.
- **READ FAIL with a lever PASS:** keep the lever. Next is the readout (codes from Welford atom centroids instead of random phases)
  or the size of the word table.
- **Both levers FAIL:** memorization is not the word table's alone. Next: a census of what the reader gets wrong (which classes /
  window patterns).

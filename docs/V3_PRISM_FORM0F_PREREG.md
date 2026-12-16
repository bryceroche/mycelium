# Prism Form 0f — the frozen-tile reader (pinned 12-15, before any Form 0f run)

**Why.** Zero-GPU reads after Form 0e (descriptive; artifacts named below):
- **The bottleneck is per-mention evidence, not the organs.**
  - Pairs over the cache: partner roles from the cache -0.011; true partner roles +0.061 (ceiling); layout alone +0.001
    (prism_pair_headroom.json).
  - Juliet joint decoding: 0.384 vs per-mention 0.386; vote over all states 0.36-0.37; the best state that exists: 0.931
    (audit_joint_headroom / audit_juliet_marginals). The discrete side cannot amplify weak evidence.
- **The window holds more than NB extracts.** Logistic regression on NB-LOCAL's features: 0.464; plus the mention's own sentence:
  0.491; plus the question sentence: 0.451; plus position: 0.476 (prism_context_headroom.json; NB 0.437).
- **Frozen random phases carry the counts.** A bundle of frozen unit phasors is a random projection of the count vector (the twins
  read, 12-15). With a linear map: P=256 window 0.435 / +sentence 0.450; P=1024 window 0.457 / +sentence 0.483
  (prism_frozen_bundle_1024.json).
  - The learned-phase readers topped out at 0.38-0.41. Freezing the phases removes the memorization.
  - **These numbers were found while exploring P and lanes on test:** descriptive only. This pin is the confirmatory run, on fresh
    phase seeds.

**Theory lines served:** the twins (counts <-> phases: the conjugate unbind recovers a count); learned content never meets learned
content (frozen word codes; one linear map reads them); "overfit the Tree, generalize the reader" (nothing in this reader can
memorize a problem).

**Classification change (recorded; decided by Claude per the 12-15 delegation):** the Form 0 pin called the linear readout a
measurement control "never built forward." That was this campaign's own pin language, not a ruling. The PURE BT definition allows
single linear maps, and the reader is not covered by the BT ruling. With frozen word codes, a single linear map is buildable forward
as the reader's head.

## The reader (scripts/run_prism_f0f.py)
- Every feature owns a frozen random unit phasor, P = 1024. Codes are drawn in a fixed order over the sorted train feature keys;
  test-only features are dropped (unseen).
- A mention = three RMS-normalised lanes: window words (+-6) | non-word features (q flag, decade, exact value) | own-sentence words,
  concatenated as [Re, Im] (6144 reals).
- Readout: one linear map + bias to the round-1 classes (direct, as in the probe), softmax CE + L2 (sklearn's objective), full-batch
  Adam in tinygrad, 600 steps.
- C is chosen by 5-fold GroupKFold over TRAIN problems from the grid {0.0003, 0.001, 0.003}; ties go to the smaller C.

## Witness
- **F0fW (CPU): PASS** (docs/artifacts/prism_f0f_witness.json). P=128 subset: the tinygrad fit agrees with sklearn's optimum on
  0.985 of test predictions; objectives 1.5853 vs 1.5832; features deterministic per phase seed.

## Runs
- Phase seeds 1 and 2 (the exploration seed 20261215 is excluded). GPU (DEV=PCI+AMD), one run each.

## Bars (test, round 1; the number law)
- **F0f-BEAT:** r1 >= 0.4574 (NB 0.4374 + 0.020) on both phase seeds. Prediction 75%.
- **F0f-SENT (descriptive):** the class-51 / rare split vs NB (0.868 / 0.187).

## What follows
- **BEAT PASS:** the frozen-tile reader is the reader. Its evidence feeds the organs, with the headroom reads re-run on its
  posteriors first (pairs over it; Juliet joint / vote decoding over it). The round-2 head and an offset-stamped lane are the next
  reader additions, each with its own bar.
- **BEAT FAIL:** the exploration result does not replicate on fresh codes. Next: a census of the seed spread (the number law).

## VERDICT AS IMPLEMENTED (12-15): F0f-BEAT FAIL (0.349 / 0.414 vs 0.4574). Under investigation: an unconverged fit

| phase seed | C (CV) | CV acc | test round 1 | class 51 | rare | final train objective |
|---|---|---|---|---|---|---|
| 1 | 0.001 | 0.440 | 0.349 | 0.510 | 0.255 | 2.518 |
| 2 | 0.001 | 0.421 | 0.414 | 0.751 | 0.218 | 2.961 |

- **The suspected defect:** the full-batch Adam fit (600 steps, lr 0.01) has not converged at P=1024. The two convex objectives end far
  apart (2.52 vs 2.96) and far above the witness's ~1.6. Test sits well below CV on seed 1. The witness checked 1500 steps at P=128,
  not the run's settings: **a mis-specified witness**.
- Running: sklearn's exact optimum on seed 1's features vs the tinygrad fit at 600 / 3000 steps (CPU).
- **If confirmed:** the fix (a convergence criterion verified at the run's own P and steps) is pinned as a named amendment and re-run on
  fresh phase seeds 3 and 4. This verdict stands as the record of the form as implemented.

## AMENDMENT A (12-16, pinned before any Amendment-A run): a converged fit; C fixed; fresh phase seeds 3 and 4
- **The defect, confirmed (CPU):** sklearn's exact optimum on phase seed 1's features reads round 1 at **0.4869** (class 51 0.811),
  against 0.349 from the 600-step fit. The encoding works; the optimizer did not converge.
- **Fix:** fit() trains to convergence. Full-batch Adam, lr 0.05, halved when the objective rises between 200-step checks; stop at a
  relative change < 1e-6 or 20000 steps.
- **F0fW-A (GPU, the run's own settings: P=1024, full train, seed 1, C=0.001; no test labels): PASS**
  (docs/artifacts/prism_f0f_witness_a.json).
  - Train objective: tinygrad 1.57388 vs sklearn 1.57383.
  - Train-prediction agreement: 0.996.
  - Fit time: 1340 s.
- **C fixed at 0.001.** Train-only 5-fold CV chose it in all three prior CV runs (exploration seed; phase seeds 1, 2). This selection
  used no test labels. A converged CV grid would cost about 6 h per seed.
- **Runs:** fresh phase seeds 3 and 4 (seeds 1 and 2 are spent). The bar is unchanged: F0f-BEAT r1 >= 0.4574 on both. Prediction 80%.
- The as-implemented verdict above stays the record of the 600-step form.

## VERDICT, AMENDMENT A (12-16): F0f-BEAT PASS (both fresh phase seeds)

| phase seed | C | test round 1 | class 51 | rare | train objective |
|---|---|---|---|---|---|
| 3 | 0.001 | **0.4822** | 0.811 | 0.291 | 1.5730 |
| 4 | 0.001 | **0.4818** | 0.807 | 0.293 | 1.5735 |
| bar / NB-LOCAL | | 0.4574 / 0.4374 | 0.868 | 0.187 | |

- **F0f-BEAT PASS:** 0.4822 / 0.4818 >= 0.4574. The seeds agree within 0.0004.
- It beats the counted cache by +0.045 overall and +0.10 on rare classes, giving back 0.06 on class 51.
- **The frozen-tile reader is the reader:** frozen random phases for every feature, three lanes (window / number features / own
  sentence), one L2 linear map, fit to convergence. Nothing in it can memorize a problem.
- **What carried it:** freezing the codes (the learned-phase readers topped out at 0.38-0.41); the sentence lane (+0.027 in the probe);
  and a converged fit (the 600-step version read 0.349 / 0.414).
- **Next (per §What follows):** re-run the headroom reads on this reader's posteriors first (Juliet joint / vote decoding; pairs over
  it). Then the round-2 head and an offset-stamped lane, each with its own bar.

**Descriptive (stacked bowls, Bryce's gut 12-16; exploration seed; prism_stacked_bowls.json):** the three lanes bound to prime-clock keys
and bundled into ONE P=1024 vector read 0.475 (vs concatenated 3x1024: 0.483), so a third of the volume costs about 1 SE. At P=3072 the
stacked bundle read 0.464 (lower than P=1024): an unexplained shape. The suspects are the fixed C (tuned for another dimension) and an
unconverged fit. Under the texture rule it gets a mechanism probe before anything is built on it.

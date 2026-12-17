# Prism glare filter + canyon census (zero-GPU; pinned 12-17, before any read)

**Bryce's gut (12-17):** "musical keys as primes. angle of the sun can make a glare on the glass. plants reflect green spectrum
light because it's the most energetic and can be disruptive. the clutch is important. nazare wave ... funnels energy and
constructive interference into monster wave."

**Claude's reading (labelled):**
- **Glare:** the reader's leaf scores are swamped by the common leaves (the top leaf is 28% of mentions; leaves seen < 30 times
  read 0.000 fine). A polarizer subtracts a fraction beta of each leaf's log training frequency before Juliet sums the scores.
  This is long-tail logit adjustment. Not tried before in the F2/Juliet era (Form 0 ADDED a fixed log prior; the closed
  temperature check only sharpens).
- **Nazaré:** weak signals stack only if their errors differ. Before building the few-weight structured loss (the clutch), measure
  the ceiling of stacking the whole signals with a few fixed weights.
- **Green** (all-but-the-top feature cleanup, a reader refit on GPU) is held behind the glare read. **Primes** map onto the parts
  head in log space (already read); parked for zero-shot unseen leaves.

## Part 1: the glare read (scripts/audit_glare.py; F2 dumps, seeds 5 and 6, passes 1 and 3)
- Prior pi(c) = (train count of leaf c + 1) / (n_train + NC), NC = 283 (the unseen bucket gets count 0 + 1).
- Juliet's state score: s = sum_m [log p_m(leaf_m) - beta * log pi(leaf_m)]. beta in {0, 0.1, 0.25, 0.5, 0.75, 1.0}; beta = 0
  is the F2 reader. beta is chosen by train out-of-fold ANS (ties to the smaller beta). Test ANS is reported at the chosen beta.
- **The fire rule:**
  - **GLARE GO:** test ANS >= +0.020 over beta = 0 at pass 1 on both seeds. The polarizer enters the clutch as a knob and the
    reader's default read.
  - **NO:** under +0.010 on both seeds.
  - **Anything else:** mixed; reported, and decided by the gut, labelled.
- **Descriptive:** fine accuracy of the per-mention argmax of (log p - beta log pi) by train-count band (< 30, 30-100, >= 100);
  ANS on the tail problems (any mention's leaf seen < 100 times); test ANS at every beta (printed, never chosen from).

## Part 2: the canyon census (scripts/audit_canyon.py; pass 1, seeds 5 and 6)
Each signal scores Juliet's states on its own, out-of-fold on train, full-fit on test:
- **READER:** sum_m log p_m (F2 dump).
- **PARTS:** sum_m log softmax(parts-head leaf score) (the parts head of V3_PRISM_PARTS_HEAD_PREREG, same folds, C = 0.001).
- **PAIRS:** sum over pairs of the state's pair-bit log-likelihood under the TEXT pair model (V3_PRISM_RESONANCE_PREREG; C as
  banked by out-of-fold AUC, 0.1 on both seeds).
- **PRIOR:** sum_m log pi(leaf_m) (the glare itself, as a signal).
- Radius is not a standalone state score (it is a weight; its verdict: log p already carries it), so it is out of the census.

Per problem with any state carrying the gold answer: the gold margin = best gold-valued state's score minus best wrong-valued
state's score.
- **Descriptive:** each signal's standalone ANS; Spearman correlation of gold margins between every pair of signals; the
  "complementary" count (READER wrong, the other right); the union (any signal right).
- **The ceiling (the headroom corollary: measure it first):** s = READER + w_parts PARTS + w_pairs PAIRS - beta PRIOR on the grid
  w_parts in {0, 0.25, 0.5, 1}, w_pairs in {0, 0.25, 0.5, 1, 2}, beta in {0, 0.25, 0.5, 1}, maximized ON TEST (a deliberate
  peek: an upper bound for a fixed-weight stack, never a claim). Also reported: the train-OOF-chosen grid point and its test ANS.
- **The fire rule:**
  - **CANYON OPEN:** the test ceiling is >= +0.020 over READER on both seeds. The clutch (few-weight structured loss) is built.
  - **CANYON CLOSED:** under +0.010 on both seeds. Whole-signal stacking has no headroom; the clutch is built only if it adds
    knobs the census can't see (per-part weights), and that is flagged as a gut call.
  - **Anything else:** mixed; the gut decides, labelled.

## VERDICT, part 1 (12-17): GLARE NO at pass 1 (-0.0103 / +0.0085); the tail is empty, not hidden
| seed, pass | train-chosen beta | test ANS at beta / at 0 | tail-problem ANS at beta / 0 | fine: < 30 (0 -> beta) | 30-100 | >= 100 |
|---|---|---|---|---|---|---|
| 5, 1 | 0.5 | 0.1214 / 0.1316 | 0.094 / 0.081 | 0.000 -> 0.008 | 0.049 -> 0.074 | 0.429 -> 0.359 |
| 5, 3 | 0.25 | 0.1333 / 0.1385 | 0.098 / 0.098 | 0.004 -> 0.024 | 0.080 -> 0.136 | 0.431 -> 0.414 |
| 6, 1 | 0.25 | 0.1470 / 0.1385 | 0.118 / 0.094 | 0.000 -> 0.004 | 0.043 -> 0.049 | 0.426 -> 0.398 |
| 6, 3 | 0.5 | 0.1573 / 0.1641 | 0.128 / 0.118 | 0.012 -> 0.040 | 0.124 -> 0.185 | 0.446 -> 0.374 |
- **NO:** under +0.010 on both seeds at pass 1. The train out-of-fold gain at the chosen beta is +0.004 to +0.009 on every row;
  test scatters around zero (SE ~0.014). Test values at other betas were printed (prism_glare.json) and are not chosen from.
- **What the polarizer shows (Claude, labelled):** removing the glare buys the leaves seen < 30 times almost nothing (0.000 ->
  0.004-0.008 at pass 1) while the common leaves pay 3-7 points. The rare leaves were not hidden behind the common ones: the
  reader has no evidence for them to uncover. The tail is empty, not obscured. That points the long-tail work at evidence the
  reader doesn't have (contract parts, unseen-leaf codes), not at re-weighting the evidence it has.

## VERDICT, part 2 (12-17): CANYON MIXED by the rule (ceiling +0.010 / +0.012, peeking at test); read as closed (gut, labelled)
| seed | standalone ANS: READER / PARTS / PAIRS / PRIOR | margin Spearman READER~PARTS / READER~PAIRS / READER~PRIOR | union | test ceiling (at w_parts, w_pairs, beta) | train-chosen -> test |
|---|---|---|---|---|---|
| 5 | 0.132 / 0.094 / 0.007 / 0.044 | 0.843 / -0.018 / 0.630 | 0.174 | 0.1419, +0.0103 (0.25, 0.25, 0.25) | (0.25, 0.25, 0.5): -0.0017 |
| 6 | 0.138 / 0.118 / 0.007 / 0.044 | 0.841 / -0.024 / 0.637 | 0.185 | 0.1504, +0.0120 (0, 0.25, 0.25) | (0, 0, 0.25): +0.0085 |
- **By the rule: mixed.** Not OPEN (both under +0.020). Not CLOSED (seed 5's ceiling is +0.0103, 0.0003 over the line).
- **The swells:** READER and PARTS are one wave (margin correlation 0.84 on both seeds; built from the same inputs). PAIRS is
  independent (about 0) but cannot pick a state alone (0.007; pair bits barely separate states). The union of signals right is
  0.17-0.18 vs the reader's 0.13-0.14, but no fixed weighting reaches it.
- **Claude's gut (labelled): read as closed.** A fixed-weight stack that peeks at test reaches half the bar; the honest
  train-chosen stack moves -0.002 / +0.009. The clutch (few-weight structured loss) would have to win through knobs the census
  can't see (per-part weights), on swells that are mostly one wave. I hold it rather than build it. With the glare read, this
  says the long tail needs evidence the reader doesn't have, not a better mix of the evidence it has.

# Text -> WL color: is the pure-math tree's coarse descent readable from words? (zero-GPU) -- PREREG

Pinned 2026-12-15 before any accuracy is read. Theory lines: the two trees (growth by pure math, Bryce 12-15), the coarse-to-fine
breath loss (early breaths graded at coarse levels), §12 (typed structure in; zero learned weights here). It follows
scripts/census_wl_trees.py, where WL refinement of the GSM8K gold graphs closes in about six rounds and rounds 0-2 recur (atoms).

## Feasibility (structure only, read before this pin)
- **Data:** 3,364 GSM8K problems from the rel-DSL train rows. 11,619 given vars carry numeral mention spans; 23 do not.
- **Split by problem:** 2,683 train / 680 test problems (9,307 / 2,312 vars). The witness found them disjoint.
- **Round 1 (the var's own type + the roles it plays in its factors):** 58 colors, majority share 0.469.
- **Round 2:** 273 colors, majority share 0.285.

## The read (`scripts/audit_text_wl.py`)
**Features, all zero-weight:**
- the words within ±6 tokens of each mention;
- the log-10 decade of the value;
- a last-sentence flag.

**Predictors:**
- MAJ: the training majority.
- NB: multinomial counts, Laplace 1.
- WC: a Welford running-mean centroid per color.
- MAG: NB on the decade + flag only, so no words.
- SHUF: NB trained on permuted labels.
- BIRCH: unsupervised clustering at thresholds 0.5 / 0.7 / 0.9.

**Bars (test problems):**
- **TW (VOID if broken):**
  - the splits are disjoint by problem (read: PASS);
  - SHUF r1 is within 0.02 of MAJ r1.
- **TX-1 WORDS READ THE ROUND-1 ROLE:** NB r1 >= MAJ r1 + 0.10 and >= MAG r1 + 0.03. Prediction 70%.
- **TX-2 WORDS READ ROUND 2:** NB r2 >= MAJ r2 + 0.10 and >= MAG r2 + 0.03. Prediction 45%.
- **TX-3 WELFORD CENTROIDS:** WC r1 >= MAJ r1 + 0.05. Prediction 40% (a centroid ignores class priors).
- **TX-4 (descriptive):** BIRCH leaves, test NMI with the r1 color, and cluster-majority accuracy at each threshold.

**Scope:**
- Given vars only (the numerals); derived vars and factors (cue spans are noisy pen output) are not read here.
- Mention spans are pen-written.
- GSM8K train problems only; MATH-500 untouched.
- Bag-of-words is a FLOOR for what a structured reader can read, not a ceiling.

## Verdict (2026-12-15, @ 706492ac; docs/artifacts/text_wl.json): VOID (witness mis-specified)
- **TW broken:** SHUF r1 0.448 vs MAJ r1 0.481 (gap 0.033 > 0.02).
  - Mis-specified, not a leak: NB on permuted labels keeps the prior, but its word likelihoods push predictions off the majority
    class into noise, so it can sit BELOW majority.
  - The splits are disjoint (TW's other half passed).
  - No re-pin; the numbers below are descriptive only.
- **Descriptive (test):**

  | | MAJ | MAG (no words) | NB (words) | WC (Welford centroid) |
  |---|---|---|---|---|
  | round 1 | 0.481 | 0.490 | 0.539 | 0.116 |
  | round 2 | 0.289 | 0.289 | 0.315 | 0.049 |

  - NB is +0.057 over majority on round 1 (TX-1's +0.10 would have failed either way) and +0.026 on round 2.
  - WC fails badly: with 58 colors and a 47% majority, a centroid without priors scatters.
  - BIRCH (unsupervised; NMI is inflated by leaf count):
    - threshold 0.5: 7,169 leaves on 9,307 points, NMI 0.29, cluster-majority acc 0.417;
    - threshold 0.7: 5,868 leaves, NMI 0.23, acc 0.469;
    - threshold 0.9: 560 leaves, NMI 0.12, acc 0.504.
- **Reading:**
  - Local word statistics around a numeral carry little of its round-1 role (the roles it plays in its factors): about +0.05.
  - This is the banked binding theorem again (C2: concepts are bindings, not classifiable from surface). A var's WL color is
    relational, so it is decided by which other mentions it combines with, not by the words beside it.
  - The coarse descent of the Concept Tree cannot be read mention-by-mention. Descending it IS the binding problem: the reader's
    breaths must relate mentions to each other (phase binding across mentions), and per-mention lexical statistics are only a weak prior.
  - Scope: bag-of-words floor; given vars only.

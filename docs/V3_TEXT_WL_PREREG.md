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

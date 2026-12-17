# Prism two-trees headroom: Welford leaf centroids shrunk toward the family tree and the contract tree (zero-GPU; pinned 12-17, before any read)

**Why:** the F2 dump shows a dead tail. Seed 6 pass-1 fine accuracy is 0.000 on leaves seen fewer than 30 times in train (11.7% of
test mentions), 0.043 at 30-100 (7.6%), and 0.426 at 100 or more (80.7%). 201 of the 282 leaves have fewer than 5 train examples.
The linear head treats leaves as unrelated buckets, and C = 0.001 shrinks the rare ones to nothing.

**Bryce's gut (12-17):** "the two Trees encode the network's understanding of English, grown by Welford statistics. A DSL contract
gives each leaf its inputs and outputs; a leaf's parent is the centroid of its family." Later, the same day: "musical keys (centroid
families?), reflections, and 2 Trees".

**Claude's reading (labelled):**
- **Tree 1, the family tree:** leaf -> parent (the round-1 colour). The key is the family; the leaves are its notes.
- **Tree 2, the contract tree:** leaf -> its parts.
- **Reflections:** siblings mirror around the parent centroid. In a Welford family the parent is the count-weighted mean of its
  leaves, so a leaf's deviation is balanced by its siblings'.

**Fixture fact (measured before pinning, from the gold graphs):**
- A leaf's contract is exact. It is its own round-1 colour plus the multiset of (its role in each incident factor: arg / min / sbt /
  num / den / res, that factor's round-1 colour). This is the WL definition, so every leaf has exactly one signature.
- There are 34 distinct parts, with a median of 3 per leaf.
- 91% of the 252 leaves seen fewer than 30 times are built entirely from parts seen at least 100 times in train.

**Theory lines served:**
- The Tree: Welford centroids and coarse-to-fine levels, with shrinkage n/(n+kappa), the ledger's form.
- Bind to combine: a leaf composed from shared parts. This is the parts arm's eventual Pure-BT form; it is not built here.

## The read (scripts/audit_two_trees.py; numpy only; phase seeds 5 and 6; the F2 features: P=1024, three lanes)
- **Features:** whitened per dimension (train mean and standard deviation).
- **Centroids:**
  - Per leaf: n_c and mu_c (Welford).
  - Per parent: mu_par, merged over its leaves.
  - Per part: mu_q, merged over every leaf that contains the part, weighted by count.
  - Per leaf's parts: mu_parts(c), the mean of mu_q over c's parts.
- **Arms:** mu~_c = (n_c mu_c + kappa * target) / (n_c + kappa), with
  - T0: no target (kappa = 0);
  - T1: target mu_par;
  - T2: target mu_parts;
  - T12: target (mu_par + mu_parts) / 2.

  Score: logit_c = -||x - mu~_c||^2 / tau + log(n_c + 1). A leaf with n_c = 0 in a fold sits at its target under T1, T2 and T12,
  and is absent under T0.
- **Choices on train only:**
  - kappa in {1, 3, 10, 30, 100} and tau in {0.25, 0.5, 1, 2, 4} x d, by out-of-fold log-likelihood. GroupKFold(5) on the same
    problem groups as F2's folds.
  - FUSED (per arm): log p = log p_LR + beta * log p_cent, with p_LR from the F2 dump at pass 1 (out-of-fold on train, full-fit on
    test) and beta in {0, 0.25, 0.5, 1, 2} chosen by train out-of-fold fine accuracy.
  - The best arm is chosen by train out-of-fold fine accuracy of its FUSED form. Never chosen on test.
- **Reads (test):**
  - fine accuracy overall and in the bands < 30, 30-100 and >= 100 (train counts);
  - coarse accuracy;
  - Juliet ANS for LR, for each centroid arm alone, and for each FUSED arm.
- **The relay's arithmetic, checked:**
  - the share of the 585 Juliet problems with at least one mention in a leaf seen fewer than 100 times;
  - LR ANS on those problems vs the rest.

## The fire rule (pinned now)
- **TREE GO:** the train-chosen FUSED arm lifts fine accuracy on the < 100 band by >= +0.10 over LR on both seeds, AND overall
  fine accuracy is >= LR - 0.005 on both. Then a GPU head is pinned next, with an ANS bar over F2. It is parent-plus-deviation if
  T1 wins on train, parts-sharing if T2 or T12 wins.
- **NO WAKE:** the < 100 band gains less than +0.03 on both seeds (any arm, fused). Sharing can't reach the tail on these features.
  Next: brighter features.
- **Anything else:** mixed. Reported, and decided by the gut, labelled.
- **Not covered:** the 28 test mentions with leaves unseen in train. The contract tree could compose a centroid for them, but
  that needs the class inventory at test time. Recorded here as the parts arm's later zero-shot read.

## Amendment A (12-17, after the first run; instrument defect, before any verdict)
- **The defect:** the pinned tau grid {0.25 ... 4} x d is too coarse. At tau = 0.25 every centroid arm predicts only the majority
  leaf (1 distinct prediction; fine 0.2799 = that leaf's test share), on both seeds. Train out-of-fold log-likelihood chose the
  grid's edge (0.25) in every arm. The first run's identical numbers across arms and seeds are this artifact, not a read.
- **Disclosed:** while diagnosing, I printed T0's (no-shrink) TEST accuracy across tau on seed 5: 0.044 at 1e-4, 0.294 at 0.1,
  0.280 at 0.25. That is a test peek at the no-shrink arm. The choice remains mechanical (train out-of-fold log-likelihood), and
  the grid change was fixed by the edge hit, not by those numbers.
- **The fix:** tau grid {1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.25, 0.5, 1, 2, 4} x d. Everything else, including the fire
  rule, is unchanged.
- **Banked from the first run (unaffected by tau):**
  - The relay's arithmetic holds. 50.8% of the 585 Juliet problems carry at least one mention in a leaf seen fewer than 100 times.
  - The reader's ANS on those problems is 0.081 / 0.094 (seeds 5 / 6), against 0.184 on the rest.

## VERDICT (12-17, Amendment A grid): NO WAKE on both seeds
| seed | arm (train-chosen) | kappa / tau / beta | centroid alone: fine / < 100 | FUSED: fine / < 100 / >= 100 / ANS | LR: fine / < 100 / ANS |
|---|---|---|---|---|---|
| 5 | T1 | 10 / 0.1 / 0.25 | 0.293 / 0.005 | 0.3505 / 0.0194 / 0.4296 / 0.1265 | 0.3500 / 0.0194 / 0.1316 |
| 6 | T1 | 10 / 0.1 / 0 | 0.292 / 0.005 | 0.3472 / 0.0169 / 0.4262 / 0.1385 | 0.3472 / 0.0169 / 0.1385 |
- **NO WAKE:** the < 100 band gains +0.000 on both seeds. T2 and T12 are within 0.003 of T1. Train out-of-fold chose beta = 0 or
  0.25, so the centroid term is near-useless next to the linear head.
- **The centroid instrument is weak on these features:** alone it reaches at most 0.29 overall, against LR's 0.35.
  Sharper temperatures (seen in the Amendment A debug, on test) trade the common leaves away for 0.07 on the tail.
- **The relay's arithmetic (banked in Amendment A):** half of the Juliet problems carry a tail mention, and those problems score
  ANS 0.08-0.09 vs 0.18. The tail is where the answers are lost. This read did not reach it.
- **Claude's gut (labelled; a flagged deviation from the pinned "next: brighter features"):**
  - A rare leaf differs from its siblings by RELATIONAL facts: the types of the factors it sits in, and the roles of its
    partners. The window and sentence lanes are local, so no centroid over them can separate siblings. The pair-headroom ORACLE
    (+0.04 from partners' gold roles) points at the same wall.
  - The parametric parts head is untested: a linear head over the 34 contract parts, each seen at least 100 times. Juliet would
    score a state by the parts of its leaves, so a rare leaf is read through common parts.
  - That is a zero-GPU read and gets its own pin. "Brighter features" stays next if it fails.

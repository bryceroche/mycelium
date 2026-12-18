# Prism knots: order and crossings in the reader's evidence (zero-GPU instrument; pinned 12-17, before any read)

**Bryce's gut (12-17): "knots."**

**Claude's reading (labelled):** a knot is defined by its crossings, and each crossing records which strand goes over. The reader
sees neither:
- the +-6 window is an unordered bag (no side, no position);
- only alphabetic tokens enter it, so a neighbouring number, the other strand at the crossing, is deleted.

Banked context reads (prism_context_headroom.json, coarse level) already cover the sentence lane (+0.027, adopted), the question
lane (-0.013) and position (+0.013); pair-level unit match is in the choke-up read. Word order and crossings were never read.

## The read (scripts/audit_knots.py)
**The instrument:** sklearn multinomial LogisticRegression on sparse count features (DictVectorizer fit on train), fine head (283
classes, the F2 labels). sklearn is the measuring instrument here, as in the context headroom read; the reader of record stays the
tinygrad torus. All arms share it, so the comparison is like for like. Each arm keeps everything in the one before:
- **BASE:** the F2 reader's own keys: window words (w:), the question flag, decade, exact value, own-sentence words (s:).
- **OVER-UNDER:** + each window word tagged by side (wl: / wr:), + the exact tokens at offsets -2, -1, +1, +2 from each occurrence
  (numbers written as #).
- **CROSSING:** + for the nearest number token on each side (not this mention's own occurrences): the words between them (xl: / xr:,
  only if <= 6 tokens apart, else xl:far / xr:far), the whole bridge as one key when <= 3 words (xlb: / xrb:), the neighbour's
  decade (xld: / xrd:), and unit match (the first word after this number equals the first word after the neighbour: um:L / um:R).

C in {0.03, 0.1, 0.3, 1} per arm, chosen by train out-of-fold ANS (GroupKFold(5) by problem; ties to the smaller C). Test is the
full-train fit at that C. Juliet reads the probabilities exactly as for F2 (AF.ans_read).

**The instrument has no phase seed** (sparse features, deterministic fit), so the seed-5/6 twin of the earlier bars cannot apply
here. THE NUMBER's other form governs: a single read needs >= +0.020.

## The fire rule
- **KNOT GO:** OVER-UNDER or CROSSING (the better by train OOF ANS) beats BASE by >= +0.020 test ANS. A GPU refit of the F2 reader
  with a fourth frozen-code lane for the new keys follows, on seeds 5 and 6, with the usual both-seeds +0.020 bar over F2.
- **NO:** under +0.010.
- **Anything else:** mixed; reported, gut decides, labelled.
- **Descriptive:** fine accuracy by train-count band (< 30, 30-100, >= 100); ANS on tail problems; the paired bootstrap SE of the
  ANS difference (2,000 resamples of test problems); BASE's ANS beside F2's (0.132 / 0.138) to show where the instrument sits.

**Claude's guess (labelled, not a bar):** OVER-UNDER moves the 30-100 band more than the < 30 band; if anything reaches the rare
tail, it is CROSSING.

## VERDICT (12-17): KNOT GO. CROSSING +0.0359 test ANS over BASE (paired SE 0.0128); OVER-UNDER +0.0120 (SE 0.0124)
| arm | features | C (train OOF) | train OOF ANS at C | test ANS | tail-problem ANS | fine | < 30 | 30-100 | >= 100 |
|---|---|---|---|---|---|---|---|---|---|
| BASE | 11,586 | 0.1 | 0.1333 | 0.1333 | 0.084 | 0.344 | 0.000 | 0.049 | 0.422 |
| OVER-UNDER | 27,081 | 0.3 | 0.1487 | 0.1453 | 0.121 | 0.339 | 0.008 | 0.074 | 0.412 |
| CROSSING | 33,014 | 0.1 | 0.1571 | 0.1692 | 0.141 | 0.371 | 0.004 | 0.093 | 0.450 |
- **KNOT GO:** the train-chosen arm (CROSSING, by train OOF ANS) beats BASE by +0.036 on test, about 2.8 paired SEs. Train
  out-of-fold agrees (+0.024 over BASE's 0.133).
- **The instrument sits where F2 sits:** BASE 0.133 vs F2 pass 1 0.132 / 0.138.
- **Where it lands:** tail problems (any leaf seen < 100 times) go 0.084 -> 0.141, and the 30-100 band nearly doubles (0.049 ->
  0.093). The < 30 band stays near zero. Fine accuracy rises on the common leaves too (0.422 -> 0.450).
- **Claude's guess, scored:** OVER-UNDER moved the 30-100 band more than the < 30 band (right). "If anything reaches the rare
  tail, it is CROSSING": wrong for leaves seen < 30 times (0.004). CROSSING reaches the tail PROBLEMS through the mid band.
- **Order alone (OVER-UNDER) is under the bar;** most of the gain is the crossing: the words to the neighbouring number, the
  neighbour's size and the unit match.
- **Next (by the rule):** a GPU refit of the F2 reader with a fourth frozen-code lane carrying the OVER-UNDER + CROSSING keys,
  seeds 5 and 6, bar +0.020 ANS over F2 on both seeds.

## Amendment A (12-17, pinned before the refit): F2K, the F2 reader with a knot lane (GPU)
- **Form:** F2 exactly (run_prism_w1.py, W1_HEAD=fine, W1_FIT=lbfgs, three passes, C by its own train-only CV), plus a fourth
  frozen-code lane (P0F_KNOT=1 in run_prism_f0f.features): the OVER-UNDER + CROSSING keys of every mention (scripts/prism_knots.py,
  the read's own keys), each key a frozen random unit phasor drawn AFTER the base codes, RMS-normalised like the other lanes.
  Features 6P -> 8P (6,144 -> 8,192). Tags PRISM_F2K_P1024_ps{5,6}, with W1_DUMP=1.
- **Witnesses (CPU, passed before launch):** K-1: the refactored keys (prism_knots.py) equal the banked read's keys on all 3,164
  rows (0 mismatches). K-2: with the lane on, the three base lanes are bit-identical to F2's on train and test (seed 5); the knot
  lane has RMS 1.0.
- **The fire rule (both seeds, pass 1, against the banked F2 pass 1 = 0.1316 / 0.1385):**
  - **F2K GO:** test ANS >= +0.020 on both seeds. The knot lane joins the reader of record.
  - **NO:** under +0.010 on both seeds.
  - **Anything else:** mixed; gut decides, labelled.
- **Descriptive:** passes 2-3, fine accuracy by band, tail-problem ANS (from the dumps), the chosen C.

## VERDICT, Amendment A (12-17): F2K MIXED by the rule (+0.0137 / +0.0205 at pass 1); the knot lane enters the reader (gut, labelled)
| seed, pass | F2 ANS | F2K ANS | diff (paired SE) | problems won / lost | tail problems F2 -> F2K | fine < 30 | 30-100 | >= 100 |
|---|---|---|---|---|---|---|---|---|
| 5, 1 | 0.1316 | 0.1453 | +0.0137 (0.0107) | 24 / 16 | 0.081 -> 0.111 | 0.000 -> 0.004 | 0.049 -> 0.062 | 0.429 -> 0.442 |
| 5, 2 | 0.1436 | 0.1573 | +0.0137 (0.0110) | 25 / 17 | 0.111 -> 0.125 | 0.000 -> 0.016 | 0.099 -> 0.117 | 0.435 -> 0.450 |
| 5, 3 | 0.1385 | 0.1504 | +0.0120 (0.0112) | 24 / 17 | 0.098 -> 0.118 | 0.004 -> 0.016 | 0.080 -> 0.124 | 0.431 -> 0.449 |
| 6, 1 | 0.1385 | 0.1590 | +0.0205 (0.0105) | 24 / 12 | 0.094 -> 0.115 | 0.000 -> 0.004 | 0.043 -> 0.062 | 0.426 -> 0.452 |
| 6, 2 | 0.1590 | 0.1590 | +0.0000 (0.0094) | 15 / 15 | 0.131 -> 0.115 | 0.016 -> 0.020 | 0.111 -> 0.148 | 0.441 -> 0.459 |
| 6, 3 | 0.1641 | 0.1675 | +0.0034 (0.0095) | 16 / 14 | 0.118 -> 0.118 | 0.012 -> 0.028 | 0.124 -> 0.136 | 0.446 -> 0.462 |
- **By the rule: mixed.** Seed 6 clears +0.020 at pass 1; seed 5 does not (+0.014). Neither is under +0.010. Nothing is claimed
  as GO.
- **Consistent where it is measured finely:** fine accuracy rises on every band on all six rows (>= 100: +1.3 to +2.6 points;
  30-100: +1.2 to +4.4). Test ANS never falls at pass 1-3 on either seed.
- **On seed 6 the write-back passes catch up** (pass 2 +0.000, pass 3 +0.003): the notebook lane recovers on that seed part of
  what the knot lane gives at pass 1. On seed 5 the gain holds through pass 3 (+0.012 to +0.014). (Claude's note at seed 5 pass 2,
  "stacks with the write-back", holds for seed 5 only.)
- **Instrument vs torus:** the sparse instrument read +0.036; the torus +0.014 / +0.021. Claude's reading (labelled): the knot lane
  folds ~21,000 train keys into one 1,024-phasor lane (2,048 reals), a random projection, so the linear map can no longer weight
  each crossing key independently as the sparse fit did. The bridge keys (one key per exact phrase) lose the most.
- **Claude's gut (labelled): the knot lane enters the reader as the new base** (it is new evidence; every band moves the same way
  on both seeds; ANS never drops), with the mixed verdict stated wherever its numbers are quoted. **Next form:** give the
  crossing keys their own lane (or a wider knot lane) so the projection stops costing the crossing its resolution; same bar.

## Amendment B (12-17, pinned before the run): F2X, the crossing on its own lane (GPU)
- **Form:** F2K with the knot lane split in two (P0F_KNOT=2): an OVER-UNDER lane and a CROSSING lane, each its own frozen codes
  (drawn after the base codes, OU then CR) and its own RMS normalisation. Features 8P -> 10P (10,240). Tags PRISM_F2X_P1024_ps{5,6},
  dumps on. Claude's reading (labelled): one lane's unit RMS was shared by ~40 OVER-UNDER keys and ~10 crossing keys per mention,
  and ~21k keys shared one 2,048-real projection; a lane of its own gives the crossing its own norm and its own planes.
- **Witnesses (CPU, passed before launch):** X-1: with KNOT=1 under the refactored code the base lanes equal F2's (train, test).
  X-2: with KNOT=2 the base lanes equal F2's bit-for-bit; both new lanes have RMS 1.0.
- **The fire rule (both seeds, pass 1, against the banked F2 pass 1 = 0.1316 / 0.1385; unchanged from Amendment A):**
  - **F2X GO:** test ANS >= +0.020 on both seeds. **NO:** under +0.010 on both. **Else:** mixed; gut decides, labelled.
- **Descriptive:** F2X against F2K per seed and pass; passes 2-3 on seed 6 (does the crossing now give Juliet what the weave
  could not reach alone?); bands and tail problems as in Amendment A.

## VERDICT, Amendment B (12-17): F2X MIXED by the rule (+0.0120 / +0.0256 at pass 1 over F2); the split is not distinguishable from F2K
| seed, pass | F2 | F2K | F2X | F2X - F2 (SE) | F2X - F2K (SE) | F2X fine: 30-100 / >= 100 (F2 -> F2X) |
|---|---|---|---|---|---|---|
| 5, 1 | 0.1316 | 0.1453 | 0.1436 | +0.0120 (0.0114) | -0.0017 (0.0099) | 0.049 -> 0.037 / 0.429 -> 0.459 |
| 5, 2 | 0.1436 | 0.1573 | 0.1538 | +0.0103 (0.0125) | -0.0034 (0.0099) | 0.099 -> 0.093 / 0.435 -> 0.470 |
| 5, 3 | 0.1385 | 0.1504 | 0.1538 | +0.0154 (0.0136) | +0.0034 (0.0109) | 0.080 -> 0.111 / 0.431 -> 0.471 |
| 6, 1 | 0.1385 | 0.1590 | 0.1641 | +0.0256 (0.0115) | +0.0051 (0.0092) | 0.043 -> 0.080 / 0.426 -> 0.449 |
| 6, 2 | 0.1590 | 0.1590 | 0.1675 | +0.0085 (0.0119) | +0.0085 (0.0091) | 0.111 -> 0.136 / 0.441 -> 0.452 |
| 6, 3 | 0.1641 | 0.1675 | 0.1709 | +0.0068 (0.0122) | +0.0034 (0.0094) | 0.124 -> 0.136 / 0.446 -> 0.460 |
(prism_f2x.json, prism_f2x_vs_f2k.json; scripts/audit_f2k.py with F2K_NEW / F2K_BASE.)
- **By the rule: mixed.** Seed 6 clears +0.020 at pass 1 (+0.026); seed 5 does not (+0.012).
- **Two things changed on seed 5, not one.** Its CV chose C = 0.0003 over 0.001 by 0.0004 fine accuracy (0.3521 vs 0.3517, a tie);
  F2K chose 0.001 on both seeds, as did F2X on seed 6. On seed 5 the tighter C moved accuracy toward the common leaves (>= 100:
  +3.0 to +4.1 points) and away from the 30-100 band at passes 1-2 (0.049 -> 0.037). The split's effect on seed 5 cannot be told
  apart from the C coin flip.
- **Like for like (seed 6, same C as F2K):** F2X - F2K = +0.005 / +0.009 / +0.003 over the three passes, each under one SE. The
  separate crossing lane is at most a small gain over the shared lane; not distinguishable here.
- **Claude's gut (labelled):** F2X becomes the reader base (equal to F2K within noise, never below it on the like-for-like seed,
  and it keeps the bands on disjoint planes, which the couples and the constitution both want). The C selection is a coin flip
  at this margin; the next reader runs pin C = 0.001 (the choice in 3 of 4 knot-lane CVs) rather than re-drawing it, flagged.

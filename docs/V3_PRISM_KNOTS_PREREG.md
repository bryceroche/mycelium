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

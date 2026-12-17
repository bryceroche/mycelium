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

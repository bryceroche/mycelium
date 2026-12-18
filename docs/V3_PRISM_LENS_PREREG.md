# Prism lens: stretch, don't tear (zero-GPU instrument; pinned 12-17, before any read)

**Bryce's gut (12-17): "lenses ... the conformal zooming, stretch not tear."**

**Claude's reading (labelled):** the reader's evidence is cut by hard edges. The +-6 window counts a word at distance 6 in full and
drops one at 7; the crossing features collapse any bridge longer than 6 tokens into one "far" key. A conformal lens on the line is
the log map: rings of log-distance magnify the near words and compress the far ones smoothly, with no edge. Ledger note: the wave-v3
clocks-and-lens census (FOCUS 0.013, "no clause headroom") was a different lens on a different task; it does not close this one.

## The read (scripts/audit_lens.py; the knots instrument, unchanged: sparse multinomial LR, fine head, C in {0.03, 0.1, 0.3, 1} by
train out-of-fold ANS, GroupKFold(5) by problem, Juliet reads the probabilities)
- **CROSSING** (the reference): the banked knots arm, re-run; it must reproduce the banked 0.1692 test ANS (+-0.002) or the read
  stops.
- **LENS:** BASE (the F2 reader's own keys, unchanged) + every word of the mention's own sentence tagged by side and log-distance
  ring (ring = floor(log2 d): d = 1 | 2-3 | 4-7 | 8-15 | 16+), + the exact tokens at offsets -2..+2 (as in OVER-UNDER), + the
  crossing on rings: the bridge words to the nearest number on each side tagged by side and by the ring of their distance from
  this number (no "far" cut-off), the bridge key when <= 3 words, the bridge length ring, the neighbour's decade, unit match.
- **The fire rule:** **LENS GO:** LENS >= +0.020 test ANS over CROSSING. **NO:** under +0.010. **Else:** mixed; gut decides,
  labelled. **Descriptive:** paired bootstrap SE, bands, tail problems.
- A GO earns the pure-BT form on the GPU: distance as a phase rotation of each word's frozen code (binding, not bucketing).

## VERDICT (12-17): LENS NO. -0.0222 test ANS vs CROSSING (paired SE 0.0116); the rings over-fit
| arm | features | C (train OOF) | train OOF ANS | test ANS | tail problems | fine | < 30 | 30-100 | >= 100 |
|---|---|---|---|---|---|---|---|---|---|
| CROSSING (re-run; banked 0.1692 reproduced) | 33,014 | 0.1 | 0.1571 | 0.1692 | 0.141 | 0.371 | 0.004 | 0.093 | 0.450 |
| LENS | 60,678 | 1.0 | 0.1632 | 0.1470 | 0.135 | 0.365 | 0.012 | 0.093 | 0.442 |
- **NO:** the lens is below CROSSING on test (-0.022, about 1.9 SE), though higher in train out-of-fold (+0.006).
- **Claude's reading (labelled):** side x ring x word over the whole sentence nearly doubles the keys, and train CV went to the grid
  edge (C = 1.0, the loosest). The out-of-fold gain did not carry to test. The stretch kept far words that the hard edge had
  dropped, and they added keys faster than evidence. The hard +-6 window is not what limits the reader; the crossing was.
- The pure-BT form (distance as a phase rotation) is not earned by this read.

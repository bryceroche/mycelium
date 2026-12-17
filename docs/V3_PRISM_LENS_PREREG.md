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

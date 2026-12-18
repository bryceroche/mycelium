# Two trees, step 4: second witnesses for the solver: chords (the transformation tree) and Juliet (zero-GPU; pinned 12-18)

**Motivation:** the beam + solver census: oracle wiring, top-2 op beam, exact executor; non-negative integral answers leave a
median of 4 candidates; BEAM+SOLVER 0.357, beam ceiling 0.639. Selection needs a witness that knows which world the text
describes. Two, side by side (Neon's suggestion adopted for the chord witness):
- **CHORD (native, the transformation tree):** each candidate assignment's M1 steps and M2 chords scored by their train counts
  (log of (count + 1) / (total + |library|)), summed; the tree's own Welford counts, no text.
- **JULIET (the frozen Prism reader as a measuring stick, not the permanent judge):** a candidate's graph implies each given's
  round-2 WL colour (prism_juliet.wl2 on the candidate FNF: the same function that built the fixture's labels); the score is the
  sum over givens of log p(that colour) under the frozen F2X probabilities at C = 0.001, pass 1 (train: out-of-fold; test: full
  fit; seeds 5 and 6). Unseen colours map to the unseen bucket. Problems without Prism probabilities (outside the Juliet set)
  get 0.

## The read (scripts/audit_witness.py)
Among each problem's CONSISTENT beam candidates (as the census; else the top-1), pick argmax of reader log p + a * CHORD +
b * JULIET; (a, b) from {0, 0.25, 0.5, 1, 2}^2 chosen by train out-of-fold answer accuracy per seed (arms: CHORD only b = 0;
JULIET only a = 0; BOTH). Test answer accuracy on all 649 test problems and on the Juliet set.

## The fire rule
- **WITNESS GO:** the train-chosen arm (over CHORD / JULIET / BOTH) beats BEAM+SOLVER (0.357) by >= +0.10 test on both seeds.
- **NO:** under +0.03. **Else:** mixed. Descriptive: each witness alone; the fixture check (the gold assignment's colours
  reproduce the fixture's r2 for every given).

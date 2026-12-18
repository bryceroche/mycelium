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

## VERDICT (12-18): NO by the rule (JULIET chosen on both seeds, +0.029 test, SE 0.013; NO under +0.03): a hair under the line
Fixture check: the candidate-colour function reproduces the fixture's labels on every problem (0 differ). All 649 test problems
carry Prism probabilities.
| seed | SOLVER (train / test) | CHORD a=0.25 | JULIET b=0.5 (chosen) | BOTH (train-chosen weights) |
|---|---|---|---|---|
| 5 | 0.332 / 0.357 | 0.330 / 0.364 | 0.365 / **0.387** | 0.357 / 0.394 (a 0.25, b 1) |
| 6 | 0.332 / 0.357 | 0.330 / 0.364 | 0.368 / **0.387** | 0.361 / 0.384 (a 0.25, b 1) |
- **NO by the rule:** +0.029 on both seeds (the bar for NO is under +0.03). Train OOF agrees (+0.034 / +0.036). Recorded as
  NO; the margin is one thousandth.
- **CHORD adds nothing (+0.006 test, -0.002 train):** chord frequency cannot tell the inverse pair apart: mul(g,g) and
  div(g,g) are both common, so a frequent-chord prior just prefers the popular op. Counts know what is common, not what is said.
- **JULIET adds +0.03:** the role colours carry some of the direction (div's num/den roles are part of the colour), but the
  frozen reader's per-mention colour probabilities are themselves mostly wrong at the fine level (pass-1 fine accuracy ~0.37).
- **Where this leaves selection (Claude, labelled):** 0.39 of a 0.64 ceiling at oracle wiring; neither cheap witness closes it.
  The direction is decided by which quantity the text says is per which: the binding between a rate word and its two numbers,
  read in order. That is a reader job at the step (the Pure-BT's binding), not a prior. Selection is parked here with its
  numbers; the next read is the wiring (which numbers feed which step), the larger unknown.

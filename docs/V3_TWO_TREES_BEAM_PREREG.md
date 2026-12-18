# Two trees, step 3: the beam + solver census: neural proposes the inverse pair, symbolic disposes (zero-GPU; pinned 12-18)

**Motivation:** step recognition (V3_TWO_TREES_STEPS_PREREG.md, descriptive): the reader's top-2 holds the gold op for 0.848 of
steps, and every step of a problem for 0.624 of problems (top-1: 0.285). The direction errors (mul/div, add/sub) are what an
executor can decide. The ALTERNATION RULING, measured: does a symbolic consistency check pick the right assignment out of the
reader's beam, with no answer key?

## The census (scripts/audit_beam.py; ORACLE WIRING: the gold graph's arguments and givens; only ops are proposed)
- **Reader:** the step-recognition TEXT+STRUCT OP model (C = 0.1), fit on all train steps; test probabilities per step.
- **Beam:** every assignment of each step's top-2 ops (at most 512 per problem, by joint reader probability).
- **Solver:** executes each assignment in exact rationals (sub = a0 - a1, div = a0 / a1; division by zero invalid). CONSISTENT
  = every intermediate and the answer non-negative, and the answer an integer (a property of the dataset's answers, not the key).
- **Arms (test answer accuracy against gold):** ORACLE-OPS (gold ops executed: the executor/fixture check, expected ~1.0);
  READER (top-1 assignment executed); BEAM+SOLVER (highest-probability consistent assignment; else top-1); BEAM-ANY (some
  assignment in the beam gives gold: the ceiling of this beam). Train numbers from out-of-fold (GroupKFold 5) for the same arms.
- Not comparable to the Prism ANS (0.166): the wiring here is oracle. That gap is the next read (wiring).

## The fire rule
- **ALTERNATION GO:** BEAM+SOLVER >= READER + 0.10 test answer accuracy. The solver earns the direction job; the next reads
  remove the oracle wiring.
- **NO:** under +0.03 (consistency does not discriminate the inverse pair). **Else:** mixed.
- **Descriptive:** consistent assignments per problem (how often the check leaves exactly one); BEAM+SOLVER by step count.

## VERDICT (12-18): MIXED (+0.062 test: 0.296 -> 0.357; train OOF +0.047). The beam holds the answer; the check is too weak to find it
| arm (answer accuracy, oracle wiring) | train OOF (2,515) | test (649) |
|---|---|---|
| ORACLE-OPS (executor check) | 1.000 | 1.000 |
| READER (top-1 ops) | 0.285 | 0.296 |
| BEAM+SOLVER (non-negative, integral) | 0.332 | **0.357** |
| BEAM-ANY (ceiling of the top-2 beam) | 0.652 | **0.639** |
Consistent distinct answers per problem: median 4; exactly one 3.9%; none 0.8%. Test by step count: 2 steps 0.46, 3 0.35,
4 0.30, 5 0.31, 6 0.26, 7+ under 0.15.
- **MIXED:** the solver's check adds +0.062 (bar +0.10). The executor is exact (ORACLE-OPS 1.000), so the 0.357 -> 0.639 gap is
  entirely SELECTION: non-negativity and an integral answer leave a median of 4 candidate answers.
- **Claude's reading (labelled): the solver needs a second witness, not a stricter rule.** A stronger disposer must say which
  world the TEXT describes, and the system already owns one independent witness: Juliet's fine-leaf scorer (the frozen Prism
  reader scores each mention's role from different evidence). The fingerpost rule (independent witnesses collide on truth):
  rank the consistent candidates by reader score + Juliet's score of the roles each candidate implies. The ceiling to chase is
  0.64 at oracle wiring.

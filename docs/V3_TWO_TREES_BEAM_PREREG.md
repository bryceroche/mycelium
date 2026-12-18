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

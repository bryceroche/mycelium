# Two trees, step 2: step recognition: can the text name which of the 32 steps is happening? (zero-GPU; pinned 12-18)

**Motivation:** the motif census: 32 one-step motifs (M1 = op + argument kinds + result kind) compose 100% of test problems;
problems are ~3.4 steps. The data's own word split put each / than / more / half / twice / total / times on the transformation
plane. This read asks whether those words, read AT the step, name the step.

**Neon's heads-up, adopted:** two kinds of steps must be tracked separately: LEAF steps (both arguments are numbers printed in
the text) and CHAIN steps (one or both arguments are results already in the notebook). Reported by argument kind: (g,g) leaf,
(d,g)/(g,d) mixed chain, (d,d) pure chain.

## The instrument (scripts/audit_steps.py)
- **Unit:** each rel factor of each gold graph (train 2,?? problems / test 585+; all steps).
- **Wiring is ORACLE here:** the read is given which numbers feed the step (the gold args). "Which numbers feed it" is a
  separate read; this one isolates "which step".
- **Text features (transformation plane, no learned codes):** for each GIVEN argument, at every mention of its value: the words
  within +-4 tokens, tagged by port (a0 / a1) and side (L / R); if both arguments are given: the bridge words between their
  nearest mentions; the question's words (after q_tok) tagged q; numbers written as #. Concept-plane words are NOT removed by
  hand: the classifier weighs them.
- **Structure features (from the graph, known once the wiring is):** argument kinds and result kind (that IS M1 minus op),
  and the step's depth.
- **Targets:** OP (add / sub / mul / div) and M1 (the 32).
- **Arms:** STRUCT (structure features only: the prior), TEXT+STRUCT. Sparse logistic regression; C in (0.1, 0.3, 1, 3) chosen
  by train GroupKFold(5, by problem) accuracy; test accuracy reported overall and by argument kind.

## The fire rule
- **STEPS GO:** TEXT+STRUCT OP accuracy >= STRUCT + 0.15 on test overall, AND >= STRUCT + 0.10 on mixed chain steps. The text
  names steps; the next reads are wiring (which numbers feed which step) and the notebook (pure chain steps).
- **NO:** under +0.05 overall. **Else:** mixed.
- **Descriptive:** per-kind accuracies; the confusion between ops; the top-weighted words per op.

# Two trees, step 1: the motif census: are GSM8K problems combinations of a few common motifs? (zero-GPU; pinned 12-18)

**Bryce (12-18), gut:** "combine several common motifs per GSM8K problem." Whole templates are themselves a stored cross join
(of motifs); the retrieval census found 1,407 whole shapes with the top 50 per mention count covering 55% of test. If problems
are compositions of a much smaller motif library, the transformation tree stores motifs, and a problem is composed on the fly.

## Motifs (from the gold rel-DSL graphs; values stripped; scripts/audit_motifs.py)
- **M1 (one step):** a rel factor's op with each argument's kind (given / derived) in position, and its result kind
  (query / intermediate). E.g. sub(given, derived) -> query.
- **M2 (a two-step chord):** a producer factor feeding a consumer: (M1 of producer, the consumer's argument port, M1 of consumer).
- **Composition:** a problem = its multiset of M1s plus its set of M2s.
- **Libraries:** top-N by count on TRAIN problems only (N = 10, 25, 50, 100). A problem is COVERED by a library if every one of
  its M1s (and, for the M2 library, every M2) is in it. Whole-template baseline: top-N T-GRAPH digests (same mention count, as in
  the retrieval census) and globally.

## Measured (all test-side numbers use train-built libraries)
- Distinct M1 / M2 / T-GRAPH on train; share of test motifs seen in train.
- Coverage of test problems by top-N libraries: M1, M2, whole-template.
- Motifs per problem (how many pieces compose a problem), and how many distinct M2 combinations occur vs could (no cross join:
  the composition is never stored).

## The fire rule
- **MOTIF GO:** the top-50 M2 library covers >= 0.80 of test problems (whole templates top-50: 0.55 per mention count). The
  transformation tree stores motifs at its upper level; the next read is motif recognition (which M2s does the text call for).
- **PARTIAL:** 0.60-0.80. **NO:** under 0.60 (motifs are not smaller than templates in practice; think again about the unit).

## VERDICT (12-18): NO by the rule as pinned (top-50 M2 covers 0.296); the headline is the closure: 32 one-step motifs compose 100% of test
| train-built library, top N | M1 (steps) | M2 (two-step chords) | whole T-GRAPH, global | whole T-GRAPH, per mention count |
|---|---|---|---|---|
| 10 | 0.214 | 0.046 | 0.151 | 0.228 |
| 25 | 0.960 | 0.163 | 0.227 | 0.348 |
| 50 | 1.000 | 0.296 | 0.308 | 0.410 |
| 100 | 1.000 | 0.552 | 0.379 | 0.450 |
Distinct on train: M1 32, M2 422, T-GRAPH 1,407. Seen in train: test M1s 100%, test M2s 98.9%, test whole shapes 54.7%.
Per test problem: 3.4 steps, 2.5 chords (2-9 steps). Train M2 combinations: 1,026 distinct, 764 of them seen once.
- **NO by the rule:** the bar (top-50 M2 >= 0.80) is missed. The bar was mis-set: 422 chords cannot fit in 50; my "whole
  templates top-50 = 0.55" in the motivation was the fine-leaf bag's recall, not T-GRAPH (T-GRAPH per count top-50 = 0.41).
- **The finding (descriptive, and it is the one the gut pointed at):** whole templates are an open world (45% of test shapes
  never occur in train, however big the library); steps are a closed world (32 motifs, 25 of them cover 96%, all 32 cover 100%
  of test problems), and two-step chords are nearly closed (98.9% of test chords seen). Composition closes what storage cannot:
  a problem is ~3.4 common steps combined, and the combinations themselves are mostly unique (764 of 1,026 seen once): storing
  them would be the cross join; composing them is free.
- **Consequence for the build (Claude, labelled):** the transformation tree's upper level is the 32 steps (and the ~422 chords
  above them, admitted by count); problems are never stored. The open question moves to the text: which steps, in which order,
  wired how. The next read is step recognition: for each operator moment in the text, can the transformation plane name its M1?

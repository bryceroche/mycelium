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

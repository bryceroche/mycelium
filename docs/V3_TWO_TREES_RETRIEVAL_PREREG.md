# Two trees, step 0: the template retrieval census (zero-GPU; pinned 12-18, before any read)

**Bryce (12-17/18):** "trash the prism reader and go all in on the two trees. parallelize their construction with map shuffle
reduce. avoid the sql cross join at all costs. motifs or templates are parent nodes higher up on the two trees ... build the two
trees with math and data welford stats, not what we think they should look like." The direction is adopted: the Prism reader is
FROZEN as a baseline (F2X at C = 0.001: 0.1658 / 0.1641 pass 1); no further work polishes it.

**The plan (Claude, labelled; design in the 12-18 ledger entry):** concept tree (mention atoms) and transformation tree (factor
atoms + their connecting text); Welford stats per node, merged by Chan's formula, so map (emit atoms with node paths) -> shuffle
(group by node) -> reduce (merge) is exact in any order and any parallelism; a node splits only when its data pays for it;
motifs = upper transformation-tree nodes with TYPED SLOTS (never instances: no cross join), admitted by a Welford-count gate;
problems are never stored, composed on the fly; the per-problem register (who has how much of what) is volatile.

**Why retrieval first:** the keys census showed Juliet goes 0.14-0.16 -> 0.45 when she knows the key, and 86% of test keys occur
in train. If a test problem's template is retrievable from its training neighbours, the lookup route (memorise motifs, retrieve,
bind) is the 10x lever. Measure that before building.

## The census (scripts/audit_retrieval.py)
**Template keys (gold, train-side only for retrieval):**
- **T-GRAPH:** the gold factor graph (fnf) with values stripped: a 3-round WL digest over variable nodes (given / derived /
  query) and factor nodes (ftype, op), edges labelled by argument position or result.
- **T-BAG:** the sorted multiset of the problem's mentions' fine leaves (the key Juliet's states carry).
**Representations (whole problem, TF-IDF cosine; neighbours restricted to train problems with the same number of mentions):**
- **BOW:** every word. **CHORD:** the chord progression: the ordered bridges between consecutive numbers in the text (the words
  between them as one key, "far" if > 6 words), plus consecutive-bridge bigrams. **BOTH:** the two, concatenated.
- Train problems retrieve only from train problems in OTHER folds (the reader's GroupKFold(5)), so train-side numbers are
  out-of-fold.
**Measured:** recall@k (k = 1, 5, 10, 25, 50) of the gold T-GRAPH and T-BAG among the neighbours' keys, against the POP baseline
(the k most frequent keys among train problems with the same number of mentions).
**Juliet with a retrieved prior:** p(key) over T-BAG from the top-K neighbours (similarity-weighted) + a POP floor; each state's
score += lam * log p(its T-BAG). Representation, K in {10, 50} and lam in {0, 0.25, 0.5, 1, 2} chosen by train out-of-fold ANS,
per seed; base = the frozen Prism reader (F2X at C = 0.001, pass 1).

## The fire rule
- **LOOKUP GO:** Juliet + retrieved prior >= +0.020 test ANS over the frozen base on both seeds. The tree build (map-shuffle-
  reduce, motifs with typed slots) starts from raw-text atoms.
- **RETRIEVABLE:** recall@10 (T-BAG, best representation) >= POP@10 + 0.10, even if Juliet does not clear the bar: templates are
  findable; the prior's form is what failed.
- **NOT YET (Neon's caveat, adopted):** recall@10 under POP@10 + 0.10: raw text cannot find templates. This does NOT kill the
  trees. Next: semantic chord vectors (the harvest: lookup table now, the one-time Llama run under Bryce's amendment), so that
  "gave away" / "spent" / "lost" land together.
- **Neon's horizon (recorded):** whole-problem retrieval tests the <= 4-number slice; the larger gain is 2-3-step motifs chained
  through the register, which reaches problems the Prism fixture never held.

## VERDICT (12-18): NOT YET. Raw-text neighbours find templates LESS often than guessing the popular ones
| recall over 585 test problems | T-GRAPH @1 / @10 / @50 | T-BAG @1 / @10 / @50 |
|---|---|---|
| BOW neighbours | 0.038 / 0.142 / 0.342 | 0.051 / 0.214 / 0.463 |
| CHORD neighbours | 0.022 / 0.116 / 0.272 | 0.029 / 0.185 / 0.383 |
| BOTH | 0.034 / 0.157 / 0.313 | 0.048 / 0.239 / 0.434 |
| POP (most frequent keys, same mention count) | 0.036 / 0.241 / 0.434 | 0.080 / 0.345 / 0.552 |
Juliet + retrieved prior (train-chosen): seed 5 BOW/K50/lam 0.25: 0.1590 vs 0.1658 (-0.0068, SE 0.0089); seed 6 BOTH/K10/lam 0.25:
0.1658 vs 0.1641 (+0.0017, SE 0.0089). Train OOF gains ~0 on both seeds.
- **NOT YET:** best recall@10 (T-BAG, BOTH 0.239) is BELOW POP@10 (0.345), not 0.10 above it. Per the rule (Neon's caveat), this
  does not kill the trees; it says raw text cannot find templates.
- **Claude's reading (labelled), the finding behind the number:** surface similarity is ANTI-informative about structure. Two
  problems that share words share a TOPIC (apples, bulbs, wages), and the topic is independent of the math; TF-IDF weights the
  topic words highest because they are rare. That is the binding theorem from the ledger again (concepts are bindings, not
  classifiable from surface), and it is the two trees' disjoint planes in data: the concept plane (topic) must be projected out
  before the transformation plane can be matched.
- **And a second finding:** templates are concentrated. The 50 most frequent fine-leaf bags per mention count cover 55% of test
  problems; the 10 most frequent cover 35%. A small motif library carries a large share of the fixture.
- **Next (by the rule, in the data-driven form):** split the vocabulary between the two trees by the data, not by a word list: a
  word belongs to the transformation plane in proportion to how much its presence tells about the template (information about
  T-BAG / T-GRAPH, measured out-of-fold on train), and to the concept plane when it spreads evenly over templates. Retrieval then
  runs on the transformation plane only. Then the semantic chord vectors.

## Amendment A (12-18, pinned before the read): the transformation plane, split from the concept plane by data
(scripts/audit_retrieval_tp.py; the census's keys, folds, POP baseline, Juliet prior and fire rule unchanged.)
- **The split, from data:** each word w (and each chord key) gets s(w) = the mutual information between its presence and the
  problem's T-BAG, from Dirichlet-smoothed counts (alpha 0.5 per cell), document frequency >= 5, computed on training problems
  only: per fold for train queries (from the other four folds), on all train for test queries. High s = the word tells which
  template (transformation plane); s near 0 = it spreads evenly over templates (concept plane: topic).
- **Arms:** TP-WORDS (binary word presence x s(w), cosine), TP-CHORD (chord keys x s), TP-BOTH (both, concatenated). Reported
  beside the census's BOW and POP.
- **Descriptive:** the 30 highest- and 30 lowest-s words (does the data's split look like transformation vs concept?).
- Fire rule as pinned above (LOOKUP GO / RETRIEVABLE / NOT YET).

## Amendment A VERDICT (12-18): NOT YET (TP-WORDS recall@10 0.267 vs POP 0.345); the data split the trees on its own
- **The split, unlabelled by us:** highest-s words: each as to and if in than many a for of more is has half he twice the much
  have she on did total does are his that times will. Lowest-s: wedding transport albert george crates hill julia orchard
  doughnuts piano bears trays ... alice. Function and quantity words (each, than, more, half, twice, total, times) carry the
  template; nouns and names are scenery. The concept / transformation planes are in the data.
- **Recall moved the right way, not far enough:** T-BAG@10: BOW 0.214 -> TP-WORDS 0.267 (+0.053); @1 0.051 -> 0.092; T-GRAPH@1
  0.038 -> 0.062. Still below POP@10 0.345. TP-CHORD fell (0.185 -> 0.162). Juliet + prior: +0.000 / -0.007 (train OOF +0.004).
- **Why it stops there (Claude, labelled), joined with the motif census (V3_TWO_TREES_MOTIFS_PREREG.md):** whole-problem
  retrieval cannot win in an open world: 45% of test shapes never occur in train, so no neighbour holds them. The unit is the
  STEP (32 motifs, closed). The transformation-plane words found here are the step-level evidence ("each" -> mul, "than"/"more"
  -> add/sub, "half"/"twice" -> div/mul): they belong next to the operator moment, not pooled over the problem.
- Whole-problem retrieval is closed as a form. Next: step recognition (motif census, next read).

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

# Prism parts head: read each mention's contract parts with counts, and score leaves by their parts (zero-GPU; pinned 12-17, before any read)

**Why:** the two-trees verdict was NO WAKE for centroids. Claude's gut (labelled, flagged as a deviation from that prereg's "next:
brighter features"): the parametric form of the contract tree is untested. A linear head over common parts may read rare leaves
through what they share.

**Fixture facts (measured before pinning; corrections to the two-trees prereg):**
- A leaf's contract (the WL definition) is its own round-1 colour plus a multiset of relational parts (my role in an incident
  factor: arg / min / sbt / num / den; that factor's round-1 colour, i.e. its op and its slots' kinds).
- **The own colour is implied by the relational parts.** Round 1 hashes the given's kind with its (role : op) list, and each
  relational part carries its role and the factor's op. A leaf is therefore exactly its multiset of the **26 relational parts**.
  The two-trees prereg's "34 parts" used an arg0/arg1 split that WL doesn't make. Corrected here.
- With counts, no two of the 282 leaves share a signature. With presence only, the leaves carrying 80.7% of test mentions
  collide. So the head must read COUNTS, not presence. The relay's present/absent scoring is the count-1 special case.
- 90.9% of the 252 rare leaves (< 30 train) are made only of relational parts seen at least 100 times. But 88.5% of them sit in a
  rare family, so the own colour is rare too. That is why parent shrinkage could not help.
- Relational parts per leaf: median 3, max 7. 110 leaves carry some part more than once.

## The read (scripts/audit_parts_head.py; sklearn LogisticRegression as the instrument; F2 features, P=1024, phase seeds 5 and 6)
- **Per part k:** a multinomial logistic head over the mention's count of k, classes 0 .. max count seen in train. C = 0.001 (the
  reader's C), fixed.
- **Fitting:** cross-fit on train with GroupKFold(5), the same folds as F2. The full fit on train scores test.
- **Leaf score:** s(c) = sum_k log p_k(count_k(c)), Neon's present/absent form generalised to counts.
- **Arms:**
  - PARTS: softmax over s(c) for the 282 seen leaves.
  - FUSED: log p_LR + beta * s, with p_LR from the F2 dump at pass 1, and beta in {0, 0.25, 0.5, 1, 2} chosen by train
    out-of-fold fine accuracy.
- **Reads (test):**
  - fine accuracy overall and in the bands < 30, 30-100, < 100 and >= 100;
  - coarse accuracy;
  - Juliet ANS for LR, PARTS and FUSED, overall and on the tail problems (50.8% of problems);
  - per-part test accuracy (descriptive).

## The fire rule (pinned now; the same shape as two-trees)
- **PARTS GO:** FUSED lifts the < 100 band by >= +0.10 over LR on both seeds, AND overall fine accuracy is >= LR - 0.005 on both.
  Next is a GPU parts head pinned with an ANS bar over F2: the L-BFGS fitter with one head per part, Juliet scoring states by
  parts, under the weave.
- **NO WAKE:** the < 100 band gains less than +0.03 on both seeds. The tail isn't readable from these local lanes even through
  common parts. Next: brighter relational features (as pinned in two-trees).
- **Anything else:** mixed. Reported, and decided by the gut, labelled.

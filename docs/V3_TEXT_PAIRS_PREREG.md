# Text -> wiring: can zero-weight text statistics read WHICH numerals combine? (zero-GPU) -- PREREG

Pinned 2026-12-15 before any read. It follows docs/V3_TEXT_WL_PREREG.md, where a numeral's own role was barely readable from nearby
words (VOID; descriptive +0.05 over majority; the binding theorem C2). This asks the relational question, the UM corner: a pair of
given numerals, do they share a gold rel factor? Theory lines: the two trees (descending them is binding), §13 (Concept <->
Transformation is bipartite: a pair of concepts meets only through a factor).

## Feasibility (structure only, read before this pin)
- **Units:** 16,014 within-problem pairs of given vars that both carry mentions, over 3,364 GSM8K problems; 27.5% share a rel factor.
- **Givens per problem:** mostly 3-4 (2: 409, 3: 1,588, 4: 894, 5+: 452 problems).

## The read (`scripts/audit_text_pairs.py`; split by problem as in the WL probe)
**Features, zero-weight:**
- the token distance between the nearest mentions (log2 bucket);
- a same-sentence flag;
- the words strictly between them (more than 12 words collapses to one bucket);
- the ordered decade pair;
- a question flag.

**Predictors:**
- BASE: prevalence.
- DIST: NB on distance + same sentence only.
- NB: all features.

**Bars (test problems):**
- **PW (VOID if broken):** the splits are disjoint by problem; train and test prevalence are within 0.05 of each other (structural
  witnesses only; no shuffled-label control this time, after the WL probe's mis-specified one).
- **PX-1 THE TEXT READS THE WIRING:** NB AUC >= 0.75. Prediction 55%.
- **PX-2 WORDS ADD BEYOND DISTANCE:** NB AUC >= DIST AUC + 0.05. Prediction 50%.
- **PX-3 (descriptive):** accuracy, and the share of test problems whose every given pair is classified right (NB, DIST).

**Scope:**
- Given-given pairs only. Derived intermediates have no mention, so chains through them are invisible here.
- "Shares a factor" is direct co-occurrence, not the full wiring.
- Bag-of-words floor.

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

## Verdict (2026-12-15, @ d2157f31; docs/artifacts/text_pairs.json)
BARS: PW PASS · PX-1 FAIL · PX-2 FAIL.
- **PW:** disjoint by problem; prevalence 0.276 train / 0.280 test. 15,880 pairs scored; 134 dropped where a mention did not land on a
  token.
- **PX-1 FAIL:** NB AUC 0.644 (bar 0.75).
- **PX-2 FAIL:** DIST alone reaches 0.633, so the words between the numerals add +0.011.
- **PX-3:**
  - Accuracy NB 0.696 / DIST 0.698, both below BASE 0.720 at the 0.5 threshold.
  - Every given pair right in 0.180 (NB) / 0.192 (DIST) of the 677 test problems.
- **Reading:**
  - What zero-weight statistics read of the wiring is mostly proximity: numerals close together tend to combine.
  - The words between them add almost nothing as a bag.
  - Combined with the WL probe: neither a numeral's role nor its partner is in local lexical statistics. The wiring is decided by
    structure across the whole problem (which quantity the question asks for, what each sentence's verb does to whom, co-reference).
  - That is the job of the reader's breaths (the UM / SU corners with Juliet's stall / wipeout feedback), not of a lexical door.
  - The floor is measured: distance AUC 0.63.

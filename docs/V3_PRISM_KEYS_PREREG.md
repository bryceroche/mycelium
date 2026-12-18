# Prism keys: the key the whole problem sets (zero-GPU headroom census; pinned 12-17, before any read)

**Bryce's gut (12-17): "musical notes / keys."**

**Claude's reading (labelled):** a note = one mention's leaf (what the reader guesses mention by mention); a chord = one of
Juliet's states; a key = what the whole problem sets, which tells which notes belong together. The reader never hears the key (it
sees a window and its own sentence). 88.5% of rare leaves sit in rare families. The headroom corollary: measure the ceiling of a
perfect key before building a key reader.

## The census (scripts/audit_keys.py; F2X pass-1 test probabilities, the new base, seeds 5 and 6; Juliet only, no fitting)
Juliet scores states as always; an ORACLE key reweights each state by whether its chord is in the gold key. Keys, coarse to fine:
- **K-SIZE:** the number of distinct round-1 classes among the problem's mentions.
- **K-SET:** the SET of round-1 classes among the mentions (which parents sound, not which mention plays which).
- **K-BAG:** the multiset of round-1 classes (with counts).
- **K-FINE-SET:** the set of round-2 leaves (the strongest; nearly the answer's structure, an upper reference only).
Rule: states whose key matches the gold key are kept; if none match, Juliet keeps all (the key is silent).
- **Reported:** ANS with each oracle key vs none; the share of problems where some state matches; the key's vocabulary size on
  train and the share of test keys seen in train (can a reader learn to hear it?).
- **The fire rule:** **KEY HEADROOM:** an oracle key below K-FINE-SET (K-SIZE / K-SET / K-BAG) lifts ANS >= +0.040 on both seeds
  (twice the bar, since a predicted key will be noisier). Then a key reader (whole-problem text -> key) is pinned next.
  **NO HEADROOM:** under +0.020 on both seeds for every key below K-FINE-SET: the key line closes in this form. **Else:** mixed.

## VERDICT (12-17): KEY HEADROOM. Even the 5-valued key lifts ANS +0.051 / +0.041; the set of parents is worth +0.30
| oracle key | train vocab | test keys seen in train (>= 5 times) | matched | ANS seed 5 (diff) | ANS seed 6 (diff) |
|---|---|---|---|---|---|
| none (F2X pass 1) | - | - | - | 0.1436 | 0.1641 |
| K-SIZE | 5 | 1.000 (1.000) | 1.000 | 0.1949 (+0.051) | 0.2051 (+0.041) |
| K-SET | 512 | 0.860 (0.738) | 0.829 | 0.4479 (+0.304) | 0.4632 (+0.299) |
| K-BAG | 759 | 0.834 (0.643) | 0.819 | 0.4564 (+0.313) | 0.4684 (+0.304) |
| K-FINE-SET (reference) | 948 | 0.749 (0.532) | 0.737 | 0.4957 (+0.352) | 0.4974 (+0.333) |
- **KEY HEADROOM:** K-SIZE alone clears +0.040 on both seeds; K-SET and K-BAG are ~7x the bar.
- **Claude's reading (labelled):** Juliet's failures are mostly chords in the wrong key: states that use the wrong SET of parents.
  Knowing which round-1 classes sound in the problem (not which mention plays which) takes ANS from 0.14-0.16 to 0.45-0.46. The
  K-SET key is learnable in principle: 86% of test keys occur in train. It also factorizes: "which notes sound" is 102 presence
  bits, each readable from the whole problem's text.
- **Next (by the rule):** a key reader: whole-problem text -> p(key), added to Juliet's state score.

## Amendment A (12-17, pinned before the read): the key reader (scripts/audit_key_reader.py; CPU, sklearn as the instrument)
- **Features (whole problem):** every word (a:), the question sentence's words (q:), the number of mentions (n:), and every
  mention's CROSSING keys pooled (m:; the operator phrases between numbers). Train-key vocabulary only.
- **Heads:** KEY-SET = one binary LR per round-1 class (presence among the problem's mentions; classes never present in train get
  p = 1e-4); KEY-SIZE = a 5-class LR on the number of distinct round-1 classes. C for each head family by out-of-fold log-loss
  over {0.03, 0.1, 0.3, 1}. Folds: the reader's own problem folds (GroupKFold(5)), so a train problem's key probabilities come
  from heads that never saw it.
- **Juliet:** s(state) = sum_m log p_F2X(leaf_m) + g_set * log p(SET(state)) + g_size * log p(SIZE(state)), with log p(SET) =
  sum_c [c in set] log p_c + [c not in set] log(1 - p_c). g_set in {0, 0.25, 0.5, 1, 2}, g_size in {0, 0.5, 1, 2}, chosen by
  train out-of-fold ANS (F2X pass-1 out-of-fold probabilities + out-of-fold key probabilities), per seed.
- **The fire rule:** **KEY GO:** test ANS >= +0.020 over F2X pass 1 (0.1436 / 0.1641) on both seeds. **NO:** under +0.010 on both.
  **Else:** mixed, gut decides, labelled.
- **Descriptive:** presence-head AUC; exact-set accuracy of the most likely set among each problem's states; SET-only and SIZE-only
  arms; tail-problem ANS; the paired bootstrap SE.

## VERDICT, Amendment A (12-17): KEY READER MIXED by the rule (+0.0120 / +0.0034); the predicted key keeps a sliver of the oracle's +0.30
| seed | arm (g_set, g_size by train OOF) | train OOF ANS (vs 0) | test ANS (vs F2X pass 1) | diff (paired SE) |
|---|---|---|---|---|
| 5 | BOTH (0.5, 0.5) | 0.1535 (0.1430) | 0.1556 (0.1436) | +0.0120 (0.0104) |
| 5 | SET (0.25, 0) | 0.1465 | 0.1436 | +0.0000 (0.0064) |
| 5 | SIZE (0, 0.5) | 0.1434 | 0.1470 | +0.0034 (0.0069) |
| 6 | BOTH (0.25, 0.5) | 0.1601 (0.1509) | 0.1675 (0.1641) | +0.0034 (0.0081) |
| 6 | SET (0.25, 0) | 0.1562 | 0.1624 | -0.0017 (0.0070) |
| 6 | SIZE (0, 0.5) | 0.1540 | 0.1590 | -0.0051 (0.0061) |
- **Heads:** presence (KEY-SET) mean AUC 0.743, C = 0.03; count (KEY-SIZE) accuracy 0.532 vs majority 0.485, C = 0.03. Both
  chose the tightest grid point (a grid edge; flagged).
- **By the rule: mixed** (seed 5 +0.012 is over +0.010; seed 6 +0.003). Train out-of-fold gains +0.009 to +0.011 on both seeds;
  test keeps +0.012 / +0.003.
- **Claude's reading (labelled):**
  - The oracle census was partly circular: the set of parents is a large part of the answer's structure, so its +0.30 measures
    how much of Juliet's error is structural, not how much a key reader can hear. The honest ceiling is what text can predict.
  - Heard from the whole problem's words, the key is noisy (AUC 0.74 per parent; the count barely beats the majority). A soft
    vote from noisy presence bits barely moves which chord wins.
  - The key line stays open only in a form that hears the key from evidence the per-mention reader lacks (e.g. the question's
    target and the operator phrases in sequence). Held; not fired from this read.

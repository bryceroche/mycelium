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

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

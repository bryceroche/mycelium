# Prism radius: confidence from radius in Juliet's vote (zero-GPU; pinned 12-17, before any read)

**Bryce's gut (12-17): "confidence from radius."** This is the conjugate-mirror rule (radius = confidence), applied to Juliet.

**Claude's reading (labelled):**
- Each mention's reader output, mapped onto frozen unit leaf codes, is a soft notebook phasor z_m = sum_c p_m(c) u_c (P = 1024,
  the same frozen codes as the notebook lane).
- Its radius rho_m = |z_m| / sqrt(P) is near 1 when the reader is sure, and near sqrt(sum_c p_c^2) when it is spread.
- Juliet currently counts every mention's log-probability equally. Under the rule, a confident mention should speak louder.

## The read (scripts/audit_radius.py; F2 dumps, seeds 5 and 6, passes 1 and 3)
- State score: s = sum_m rho_m^alpha * log p_m(leaf_m). alpha in {0, 0.5, 1, 2, 4} (0 = the F2 reader) is chosen by train
  out-of-fold ANS. Test ANS is reported at the chosen alpha.
- **The fire rule:**
  - **RADIUS GO:** test ANS >= +0.020 over alpha = 0 at pass 1 on both seeds. The radius weighting then enters the structured
    form, and the weave.
  - **NO:** under +0.010 on both seeds. Equal votes stand.
  - **Anything else:** mixed. Reported, and decided by the gut, labelled.
- **Descriptive:** the radius distribution; the per-mention accuracy of the top-radius quartile vs the bottom quartile (does radius
  read confidence?).

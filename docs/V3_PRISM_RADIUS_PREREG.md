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

## VERDICT (12-17): NO at pass 1 (-0.0017 / +0.0017); radius DOES read confidence
| seed, pass | train-chosen alpha | test ANS at alpha / at 0 | radius quantiles 5/25/50/75/95% | fine acc: top-radius quartile / bottom |
|---|---|---|---|---|
| 5, 1 | 0.5 | 0.1299 / 0.1316 | 0.25 / 0.31 / 0.38 / 0.49 / 0.69 | 0.520 / 0.204 |
| 5, 3 | 0 | 0.1385 / 0.1385 | 0.26 / 0.33 / 0.40 / 0.51 / 0.70 | 0.514 / 0.219 |
| 6, 1 | 1 | 0.1402 / 0.1385 | 0.25 / 0.31 / 0.38 / 0.49 / 0.69 | 0.527 / 0.198 |
| 6, 3 | 0 | 0.1641 / 0.1641 | 0.26 / 0.33 / 0.40 / 0.51 / 0.70 | 0.520 / 0.241 |
- **NO:** under +0.010 on both seeds at pass 1. Train cross-validation finds no alpha worth more than about 0.003 train ANS. Test
  values at other alphas were printed (prism_radius.json) and are not chosen from.
- **The rule holds as a reading:** the top-radius quartile of mentions is right 2.5x as often as the bottom (0.51-0.53 vs
  0.20-0.24). Radius is confidence.
- **Why it doesn't move Juliet (Claude, labelled):** a low-radius mention already has flat log-probabilities, so it barely
  discriminates between states. Juliet's sum already listens less to it. Weighting by radius double-counts what log p carries.
  Confidence from radius belongs where nothing else carries it: the notebook write-back (unit phasors with radius) and the
  commit/snap dial. It doesn't belong in a log-probability sum.

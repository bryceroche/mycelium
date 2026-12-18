# Prism bind: roles on planes, one code per word, no stored cross join (GPU; pinned 12-17, before any run)

**Bryce (12-17):** "as long as the concept and transformation trees are on disjoint planes and we are not memorizing the SQL cross
join we can aggressively memorize anything and perform phase binding on the fly ... we're building a lookup table and that's the
point!"

**Claude's catch (labelled):** today's knot lanes (F2K / F2X) ARE a stored cross join: every side x word, offset x word and
bridge-side x word key got its own frozen code (~21k keys), so "more" on the left and on the right share nothing. Binding
alone does not fix that for a linear readout (a bound code looks like any other random code); sharing needs the readout to
unbind. Unbinding role r from a role-bound lane = reading role r's own plane of PLAIN word codes. So the bound form is: one code
per word (the concept tree), roles as disjoint planes, and a readout that keeps BOTH a shared (role-free) map and per-role maps.
Under the L2 penalty the shared map carries what roles have in common and the role maps only the difference: direction is kept
("5 more than X" vs "X more than 5"; the relay's guardrail), and a rare role pools its word evidence across positions. One
linear map: no MLP, nothing learned scored against anything learned.

## F2B (run_prism_f0f.features, P0F_KNOT=3; run_prism_w1.py as F2)
- Base lanes unchanged (window w:, non-word, sentence s:). Six knot lanes, all built from the SAME word codes as the window lane
  (code("w:" + word)): L (left window words), R (right window words), XL / XR (bridge words to the left / right neighbour),
  SH (all of L + R + XL + XR: the shared, role-free plane). TR, the transformation plane: bridge-phrase keys, the neighbours'
  decades, unit match, number adjacency, none / far flags (own codes). No side x word or offset x word key exists anywhere.
  Features 9 lanes x 2P = 18,432.
- **C pinned at 0.001** (W1_C; the knots verdict's decision: 3 of 4 knot-lane CVs chose it). Dumps on.
- **Witnesses (CPU, passed before launch):** B-1: base lanes bit-identical to F2's. B-2: code sharing is real: mean cosine
  (window lane, L lane) 0.740 vs 0.001 for F2X's OVER-UNDER lane; (window, SH) 0.982. B-3: lane RMS 1.0 where items exist (XL /
  XR 0.57 / 0.55: mentions with no neighbour on a side have an empty lane).
- **Control:** F2X at C = 0.001 (F2X seed 6 already chose 0.001; seed 5 re-run as F2XC with W1_C=0.001).

## The fire rule (pass 1, both seeds, against F2X at C = 0.001: seed 5 = F2XC, seed 6 = banked F2X 0.1641)
- **BIND GO:** F2B >= +0.020 test ANS on both seeds. Bound roles replace the cross-join lanes in the reader.
- **NO:** under +0.010 on both. **Else:** mixed, gut decides, labelled.
- **Descriptive:** vs F2 (0.1316 / 0.1385); passes 2-3; bands; the count of knot codes (F2X ~21k vs F2B: words + TR keys).

## VERDICT (12-17): BIND NO (-0.039 / -0.024 at pass 1 vs the control). The control confirms the crossing lane at C = 0.001
| seed, pass | F2 | F2B (bound) | control: F2X at C = 0.001 | F2B - control (SE) | control - F2 (SE) | fine: F2 / F2B / control |
|---|---|---|---|---|---|---|
| 5, 1 | 0.1316 | 0.1265 | 0.1658 (F2XC) | -0.0393 (0.0100) | +0.0342 (0.0123) | 0.350 / 0.343 / 0.364 |
| 5, 2 | 0.1436 | 0.1607 | 0.1761 | -0.0154 (0.0095) | +0.0325 (0.0125) | 0.359 / 0.360 / 0.372 |
| 5, 3 | 0.1385 | 0.1573 | 0.1624 | -0.0051 (0.0097) | +0.0239 (0.0121) | 0.354 / 0.359 / 0.370 |
| 6, 1 | 0.1385 | 0.1402 | 0.1641 (F2X) | -0.0239 (0.0093) | +0.0256 (0.0115) | 0.347 / 0.354 / 0.370 |
| 6, 2 | 0.1590 | 0.1709 | 0.1675 | +0.0034 (0.0100) | +0.0085 (0.0119) | 0.366 / 0.367 / 0.378 |
| 6, 3 | 0.1641 | 0.1692 | 0.1709 | -0.0017 (0.0104) | +0.0068 (0.0122) | 0.371 / 0.363 / 0.384 |
(prism_f2b.json; scripts/audit_f2b.py.)
- **BIND NO:** F2B is below its control at pass 1 on both seeds (-0.039, -0.024; about 4 and 2.6 SE). Its train objective is the
  lowest of any reader (1.68 vs ~1.95), with lower test fine accuracy: it over-fits.
- **Why (Claude, labelled):** the form added planes (18,432 features, the SH plane nearly duplicating the window lane: cosine
  0.98) without TYING any readout weights; sharing was left to the L2 penalty under one fixed C. That is more freedom, not
  sharing. The principle (no stored cross join) is not refuted by this form: a test of it needs a readout whose word weights are
  literally shared across roles (one map applied to each role's unbound plane, plus a small per-side term), not more lanes.
  Named as the next form of the bind line; not fired from here.
- **Texture (two seeds, same shape):** F2B gains much more from the write-back than its control at pass 2 (+0.034 / +0.031 vs
  +0.010 / +0.003), closing to within one SE by passes 2-3. The over-fit first read leaves more for Juliet's out-of-fold marginal
  to correct. Recorded; not a claim.
- **The control, pre-committed before it ran (C = 0.001 decided in the knots verdict from train-only CV choices, 3 of 4), clears
  +0.020 over F2 at pass 1 on both seeds: +0.034 (SE 0.012) / +0.026 (SE 0.012).** The knots Amendment B verdict (F2X, C chosen
  by CV: mixed) stands as banked; this is a confirmation run, stated as such, not a retroactive GO. F2X at C = 0.001 is the reader
  base.
- **A warning in the same table:** changing only C moved seed 5's pass-1 test ANS by 0.022 (0.1436 -> 0.1658). Hyperparameter
  noise on this fixture is the size of the bar: fixed settings and both seeds, always.

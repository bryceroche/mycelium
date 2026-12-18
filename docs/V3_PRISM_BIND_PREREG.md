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

# Prism Form 0d — the map and the street names (pinned 12-15, before any Form 0d run)

**Bryce's gut (12-15):** "I know how to navigate to her house but I don't know the name of the street. I think the mental map of the
model needs our attention."

**Evidence (zero-GPU, scripts/audit_prism_f0_map.py, audit_prism_f0_census.py; descriptive):**
- **The street names.** On the frozen-code PRIOR s1 arm, nearest-centroid on the reader's own states (2-fold CV over test problems)
  reads round 1 at 0.364, against its own readout's 0.331. On the big class (round-1 class 51, 35% of mentions) the gap is
  0.709 vs 0.579. The random frozen codes are unrelated to where the classes sit in the reader's space.
- **The map.** Even read by centroid it stays below NB (0.36-0.41 vs 0.437). Class 51 is roughly "a given that gets multiplied";
  NB catches it with a few cue words anywhere in the +-6 window ("each", "times", "rows" vs "fewer", "more", "than"). With offset
  stamps alone, "each" at +2 and "each" at +3 are different features. Removing the offsets (BAG) hurt.
- The filler hypothesis is NOT supported: reader - NB is most negative in the high-cue-share tertile.

**Theory lines served:** the Live Oak Tree (Welford centroids as the codebook: "overfit the facts to the Tree"); coarse-to-fine
(zip codes: a fine code carries its coarse parent; a pooled coarse lane + a stamped fine lane).

**Ruling note (recorded, decided by Claude per the 12-15 delegation):** TREE scores the reader's state against centroids of its own
states, which is learned content meeting learned content in a score. The PURE BT definition forbids that in the BT, but it covers the BT,
not the reader (ruling text). It is allowed here. If the reader is ever folded into the BT, the codes must become frozen Tree snapshots.

## Base and arms (all: ADD encoder, fixed log prior, 40% word dropout, frozen-code style readout, one breath; scripts/run_prism_f0d.py)
- **BASE** = the banked Form 0c PRIORDROP F0 runs (same seeds; not re-run).
- **LANES (map fix):** the two-lane encoder: rms(offset-stamped bundle) + rms(pooled bag), bundled. Random codes.
- **ZIP (name fix, frozen):** code(c2) = rms(phasor(parent round-1) + phasor(child)). Siblings cos 0.50, others 0.00.
- **TREE (name fix, learned map):** zip codes shrunk toward the Welford class means of w = U_p z, with KAPPA = 50 and count cap
  2000 online, no gradient. Rebuilt exactly from a full train pass with the scoring weights before eval, so eval reads a frozen
  Tree.
- **LANES+TREE:** both halves.
- Seeds 0 and 1: 8 runs. LR 1e-2, EMA 0.999 scored (the Tree is rebuilt for the EMA weights), the H3 plateau rule (cap 20000).

## Witness
- **F0dW (CPU): PASS (12-15; docs/artifacts/prism_f0d_witness.json).**
  - eval == forward for all six lanes x codes configurations (max |diff| 0.0).
  - Every parameter gets a gradient; the Tree buffers get none.
  - Zip-code cosine: siblings 0.500, others -0.001.
  - Online Welford from N=0 over two batches equals the exact running means (2.4e-7), with exact counts.
  - rebuild_tree equals the numpy class means (1.8e-7), with exact counts.

## Bars (test, round 1; the number law; each per seed vs BASE on the same seed)
- **F0d-READ (the question):** the best arm (highest seed mean; ties go to the simpler arm) >= 0.4374 on both seeds.
  Prediction 30%.
- **F0d-MAP:** LANES - BASE >= 0.020 on both seeds. Prediction 40%.
- **F0d-NAME:** TREE - BASE >= 0.020 on both seeds. Prediction 50%.
- **F0d-ZIP (descriptive):** ZIP - BASE; TREE - ZIP (what the learned map adds over frozen zip codes).
- Descriptive: the per-class census on each arm's saved logits (class 51 accuracy vs NB 0.868).

## What follows
- **READ PASS:** Form 0 closes as a reader at the NB level. Organs go back one at a time (pairs / M family first).
- **NAME PASS, READ FAIL:** keep the Tree codes. The map is the wall; next is its evidence (the census of class 51 under the new
  readout).
- **Both FAIL:** the gut's map/name split does not carry at this scale. Next: the encoder's capacity (P, window), with the census.

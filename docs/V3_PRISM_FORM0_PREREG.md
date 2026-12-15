# Prism Form 0 — the smallest canonical reader (pinned 12-15, before any code runs)

**Why.** Prism Form 1 failed every bar (docs/V3_PRISM_FORM1_PREREG.md §15). It underfit train, landing above the label-prior loss,
and read below the majority class. So the organs (hexagon, waist, Juliet) were never tested. Form 0 asks the first question
underneath them: **can one canonical breath, scoring only against frozen codes, carry what a bag of words carries?**

**Theory line served:** the reader half of the alternation (CORE_THEORIES: MHA-free reading by phase binding, frozen-code
scoring). It builds up from the bottom: each later organ must pay its headroom over this.

## 1. Fixture and targets (unchanged from Form 1)
- The Form 1 fixture: .cache/prism_f1_fixture.jsonl, prep .cache/prism_f1_data.npz. 2,515 train / 649 test problems, split by
  sha1(pkey).
- Targets: FNF round-2 color per mention (283 classes incl. UNSEEN); round 1 = the subtree sum.

## 2. The reader (one breath, no graph, no pairs, no Juliet, no clock frame)
- m = rms( sum over offsets o of (Off_o @ word_phases) * stamp[7 + o] ): the mention's +-6 words, each bound to its prime-clock
  offset stamp (Amendment C2's slots). The same U-family message as Form 1.
- z = rms( register(mention) * U(m) ): bind with the 12-digit register (Amendment D), one Householder unitary (NOBIAS's
  primitive, refl_m), RMS per node (Amendment I: radius kept).
- Readout: round-2 logits = tau Re<z, U_p^H code_c> / P against the frozen codes (Amendment E3), via code pullback.
- Loss: round-2 CE + round-1 CE (the subtree sum of the same head), equally weighted. One head.
- Learned parameters: word phases, Householder vectors of U and U_p, tau. No MLP, no attention, no dense matrix.

## 3. Arms
- **F0:** as above.
- **F0-DLIN (measurement control; never built forward):** identical, except the readout is a learned dense linear map z -> 283
  logits on [Re z; Im z]. It locates any failure: if DLIN reads and F0 does not, the frozen-code readout is the wall; if neither
  reads, the input is.
- Seeds 0 and 1 for each.
- Training: LR 1e-2, batch 64, weight EMA 0.999 (scored), the H3 plateau rule (arms after a 5% EMA fall; cap 20000). Each arm
  finds its own stop. A one-breath reader has its own curve, so seed 0's stop does not bind the other arms.

## 4. Witness (CPU, before GPU)
- **F0W:** the JIT eval path equals forward() (<= 1e-4), and the round-1 metric equals Form 1's metric code on the same logits.

## 5. Bars (test; the number law)
- **F0-READ (the question):** F0 round-1 accuracy >= NB-LOCAL's anchor, 0.4374, on both seeds. Prediction 40%.
- **F0-BEAT:** F0 round-1 accuracy >= 0.4574 (NB + 0.020) on both seeds. Prediction 20%.
- **F0-FIT (descriptive, reported first):** final EMA train loss vs the label-prior loss for this objective (round 1 + round 2
  entropies: 2.35 + 3.275 = 5.625). Form 1's failure mode was underfitting the prior.
- **F0-WALL (descriptive):** F0-DLIN minus F0 on round 1 (paired by seed).
- Also reported: round-2 accuracy (NB 0.3047; majority 0.280) and the round-1 majority baseline (0.368).

## 6. What follows
- **F0-READ PASS:** add one organ at a time on top of F0 (pairs / M family; then S + Juliet; then the waist; then the hexagon).
  Each one is pinned with its own headroom bar.
- **F0-READ FAIL but DLIN reads:** the frozen-code readout is the wall. The next form addresses the readout (codes from the tree's
  centroids, the Welford atoms, instead of random phases).
- **Both FAIL:** the input encoding is the wall (offset stamps x word phases). The next form examines the bundle (capacity: ~13
  words per mention at P = 256).

**F0W (12-15, CPU): PASS.** For both arms: eval vs forward max |diff| 0.0, and the round-1 metric equals Form 1's metric code.

## 7. VERDICT (12-15): F0-READ FAIL, F0-BEAT FAIL, both seeds. Branch taken: "both FAIL" (the input is the main wall)

| arm | seed | steps | train EMA loss | round 1 | round 2 |
|---|---|---|---|---|---|
| F0 | 0 | 4000 | 0.013 | 0.196 | 0.119 |
| F0 | 1 | 4000 | 0.016 | 0.191 | 0.119 |
| DLIN | 0 | 4000 | 0.043 | 0.321 | 0.201 |
| DLIN | 1 | 4000 | 0.018 | 0.314 | 0.196 |
| bar F0-READ / F0-BEAT | | | | 0.4374 / 0.4574 | |
| majority / NB-LOCAL | | | prior 5.625 | 0.368 / 0.437 | 0.280 / 0.305 |

- **F0-FIT:** both arms memorize train, about 400x below the prior loss. This is the opposite of Form 1's underfit.
- **F0-WALL:** DLIN - F0 = +0.125 / +0.123 in round 1. The frozen-code readout costs about 0.12, but DLIN is also below the majority
  class, so the input encoding is the main wall.
- Seeds agree within 0.007. Artifacts: docs/artifacts/prism_f0_*.json.
- Next: Form 0b (docs/V3_PRISM_FORM0B_PREREG.md, pinned before this verdict was banked) removes the encoder's two conjunctions.

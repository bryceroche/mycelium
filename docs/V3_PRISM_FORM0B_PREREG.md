# Prism Form 0b — remove the cross joins from the encoder (pinned 12-15, before any Form 0b run)

**Why.** Prism Form 0 (docs/V3_PRISM_FORM0_PREREG.md) fit train almost perfectly and read test below the majority class:

| F0 run | train EMA loss | round 1 (test) |
|---|---|---|
| seed 0 | 0.013 | 0.196 |
| seed 1 | 0.016 | 0.191 |

The DLIN control (a learned linear readout) read round 1 at 0.321 (seed 0): better than F0, still below the majority class
(0.368). So the input encoding is the main wall, and the frozen-code readout costs about 0.12 more.

**Hypothesis (CORE_THEORIES: never train on the cross join).** Form 0's encoder contains two conjunctions:
1. **register x context.** Binding the 12-digit register into the word bundle makes every (exact value, context) pair its own key.
   Nothing learned about "7 bags" transfers to "8 bags".
2. **word x exact offset.** Binding each word to its offset stamp makes "each" at +2 and "each" at +3 unrelated features.

NB-LOCAL (0.437) adds independent evidence: words, decade and value as separate features. Binding is AND; bundling is OR.

**Theory line served:** the cross-join fence at the reader's front door. Bind only where a conjunction is the meaning (role x
filler); bundle independent evidence.

## Arms (one breath; everything else exactly as Form 0)
- **ADD:** z = rms(U(m) + register). The register is an added lane; the words keep their offset stamps.
- **BAG:** ADD, and the words are bundled without offset stamps (a bag of word phases in the +-6 window).
- **ADD-DLIN, BAG-DLIN:** the same encoders with the learned linear readout (measurement controls; never built forward).
- Seeds 0 and 1 for each: 8 runs. Training as Form 0: LR 1e-2, EMA 0.999 scored, the H3 plateau rule per run.

## Witness (CPU, before GPU)
- **F0bW:** for all four arms, the eval path equals forward() (max |diff| 0.0), and every parameter receives a gradient.

## Bars (test; the number law)
- **F0b-READ:** the better canonical encoder (ADD or BAG, chosen per this rule: the one with the higher mean over seeds) reaches
  round-1 accuracy >= 0.4374 (NB's anchor) on both seeds. Prediction 30%.
- **F0b-UNJOIN (the hypothesis):** ADD - F0 >= 0.020 in round 1 on both seeds (removing conjunction 1 helps). Prediction 65%.
- **F0b-OFFSET (descriptive):** BAG - ADD per seed (conjunction 2).
- **F0b-WALL (descriptive):** DLIN - canonical per encoder per seed (the frozen-code readout's cost).
- Reported first: train EMA loss vs the prior loss (5.625). Does unjoining reduce memorization?

## What follows
- **F0b-READ PASS:** organs go back one at a time over that encoder.
- **UNJOIN PASS but READ FAIL:** the encoder moves the right way. Next is the size of the word table (1.08M phases vs about 8,000
  train mentions) and the frozen-code readout (Welford atom codes from the tree instead of random phases).
- **UNJOIN FAIL:** the conjunction hypothesis is refuted for this form. Next: memorization through the word table itself.

**F0bW (12-15, CPU): PASS.** ADD / BAG x F0 / DLIN: eval vs forward max |diff| 0.0; no parameter is missing a gradient.

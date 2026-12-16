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

## VERDICT (12-15): F0b-UNJOIN PASS (both seeds); F0b-READ FAIL. Branch taken: "UNJOIN PASS but READ FAIL"

| encoder | readout | s0 round 1 | s1 round 1 | s0 / s1 round 2 | train EMA (s0 / s1) |
|---|---|---|---|---|---|
| BIND (Form 0) | frozen | 0.196 | 0.191 | 0.119 / 0.119 | 0.013 / 0.016 |
| BIND (Form 0) | DLIN | 0.321 | 0.314 | 0.201 / 0.196 | 0.043 / 0.018 |
| **ADD** | frozen | **0.337** | **0.325** | 0.221 / 0.210 | 0.025 / 0.028 |
| ADD | DLIN | 0.409 | 0.410 | 0.261 / 0.276 | 0.042 / 0.063 |
| BAG | frozen | 0.323 | 0.314 | 0.198 / 0.188 | 0.088 / 0.073 |
| BAG | DLIN | 0.357 | 0.361 | 0.214 / 0.223 | 0.183 / 0.171 |
| majority / NB-LOCAL | | 0.368 / 0.437 | | 0.280 / 0.305 | prior 5.625 |

- **F0b-UNJOIN PASS:** ADD - F0 = +0.141 / +0.134 (bar 0.020, both seeds). Binding the register into the context was the main
  harm: the cross-join fence holds at the reader's door.
- **F0b-READ FAIL:** ADD is the better encoder (mean 0.331 vs BAG 0.319), and it reads 0.337 / 0.325 against the 0.4374 bar.
- **F0b-OFFSET:** BAG - ADD = -0.014 / -0.011 with frozen codes, -0.052 / -0.049 with DLIN. Dropping the offset stamps hurts on both
  seeds and both readouts. The word x offset bind is a meaningful conjunction, not a harmful cross join.
- **F0b-WALL:** DLIN - frozen = 0.072 / 0.085 (ADD) and 0.034 / 0.047 (BAG). The frozen-code readout still costs about 0.08.
- Every arm still memorizes (train EMA 0.03-0.18 vs prior 5.625). The canonical ADD arm sits below the majority class.
- Next: Form 0c (docs/V3_PRISM_FORM0C_PREREG.md): a fixed log-frequency prior on the logits, and word dropout on the reader.

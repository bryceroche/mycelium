# Prism CRF: train the reader on Juliet's choice (pinned 12-17, before any run)

**Why (Claude's gut, labelled):** every reader so far is trained one mention or one pair at a time; nothing was ever trained to
pick the right STATE. Four reads point at that gap:
- the parts map: parts are readable, the conjunction is not;
- the pair ceiling: AUC 0.66;
- the weave saturates at pass 2;
- the gold state is in Juliet's list for 72% of train problems (fine leaves), yet ANS is 0.13-0.16.

The relay agreed ("train it on Juliet's whole chord").

**Constitution check (a flag, decided and recorded per the delegated-design-flags rule; Bryce's to overrule):**
- The canon forbids "a global end-to-end answer-only loss", and its nursery loss rewards valid structure and legal bindings.
- This loss's target is the gold STRUCTURE (each mention's fine leaf), never the answer value. Every competitor is a legal binding
  from Juliet's list.
- It teaches which legal binding the text supports. Claude reads that as inside the nursery rule.

**Theory lines served:** the alternation (Juliet proposes; the reader learns from her candidates); a single linear map over frozen
features (Pure BT).

## The form (scripts/run_prism_crf.py)
- **Reader:** one linear map W (6144 x 283) + bias over the F2 pass-1 features (P = 1024, three lanes; no notebook lane). Unseen
  classes are masked (-1e4).
- **Loss:** mean per-mention CE + MU * mean over train Juliet problems of -log sum_{gold-leaf states} softmax(state scores) +
  (1/(2Cn))||W||^2, with C = 0.001 (F2's). MU = 1, fixed.
  - A state's score = the sum of its mentions' logits, equal up to a per-problem constant to Juliet's sum of log-softmax.
  - States are deduplicated by leaf tuple.
- **Candidate lists (near-miss form; fixed once before fitting):**
  - per problem: the gold-leaf state(s) + the 192 competitors the F2 out-of-fold probabilities rate highest + 64 random others;
  - problems with no gold-leaf state (28%) carry the CE term only.
- **Fitting:** GPU matmuls (tinygrad), numpy state softmax, scipy L-BFGS (m = 10, ftol 1e-9). Warm start from the MU = 0 optimum.
- **Test:** Juliet's full argmax over ALL states (not the lists), scored by the new reader's log-softmax. One pass; no weave.

## Witnesses (before any MU = 1 run)
- **W-1:** central-difference gradient check (float64, 40 problems, 4 random directions), relative error < 1e-3.
- **W-2:** MU = 0 reproduces F2's pass-1 full fit: train objective within 0.002 of the banked value, and test fine accuracy within
  0.005.

## Bars (test ANS on the 585 Juliet problems; the number law)
- **CRF-GO:** MU = 1 ANS >= F2 pass-1 ANS + 0.020 on both seeds (0.1316 -> 0.1516; 0.1385 -> 0.1585). Prediction 35%.
- **Descriptive:**
  - fine and coarse accuracy;
  - the CE and CRF terms at the optimum;
  - the W-2 reproduction's ANS.
- **What follows:**
  - **GO:** the structured loss enters the weave, with pair bits added to the state score, pinned with its own bar.
  - **FAIL:** the joint choice isn't learnable from these features by a linear map, and the line goes back to the features
    themselves (the relational lanes).

## VERDICT (12-17): CRF-GO FAIL as pinned (+0.0034 / +0.0188 over F2 pass 1); the structured loss memorizes the choice
Witnesses: W-1 PASS on both seeds (relative error <= 4e-9). W-2 PASS on both seeds (objective 2.33321 / 2.33578 vs F2 2.33479 /
2.33634; test fine 0.3505 / 0.3467 vs 0.3500 / 0.3472).
| seed | arm | test ANS | vs F2 pass 1 | test fine / coarse | train ANS (in-sample) | gold tops its list (train) | train fine |
|---|---|---|---|---|---|---|---|
| 5 | MU = 0 | 0.1350 | +0.0034 | 0.3505 / - | 0.2970 | 0.447 | 0.513 |
| 5 | MU = 1 | 0.1350 | +0.0034 | 0.2981 / 0.4439 | 0.5856 | 0.981 | 0.651 |
| 6 | MU = 0 | 0.1368 | -0.0017 | 0.3467 / - | 0.2956 | 0.447 | 0.511 |
| 6 | MU = 1 | 0.1573 | +0.0188 | 0.3033 / 0.4575 | 0.5847 | 0.983 | 0.648 |
- **CRF-GO FAIL:** seed 5 +0.0034 (+0.000 over its own MU = 0); seed 6 +0.0188 (+0.0205 over its own MU = 0). The bar does not
  bend. The seeds disagree, so the seed-6 gain is not claimed.
- **The mechanism works, and memorizes:**
  - On train the gold state tops its candidate list 98% of the time (MU = 0: 45%).
  - Train ANS doubles (0.30 -> 0.59), and test fine accuracy FALLS by 0.04-0.05.
  - 1.74M free weights separate 1,629 problems' gold states from their near-misses through features that don't transfer.
  - Even the per-mention reader shows the gap (train ANS 0.30 vs test 0.135). The reader memorizes problems more than it learns to
    read them: the cross-join trap, measured.
- **Run note:** the first chain's `tee /dev/stderr` failed under systemd after seed 5; seed 6 ran from a fixed chain (log file).
  Before it, an unattended python3.12 upgrade had stripped the AM setcap; Bryce re-ran setup_am_driver.sh.
- **Next form (Claude's gut, labelled): choke up on the LOSS.**
  - Keep the structured loss, but give it few free weights. It re-weights a few dozen shared quantities (the reader's out-of-fold
    log-probabilities as one input, the 26 contract parts, the pair cues, the radius) instead of the whole 6144 x 283 map.
  - Choose MU by train out-of-fold ANS, never in-sample.
  - Bryce's "noise-cancelling headphones" is the same move: train only on what differs between near-misses, with too few knobs to
    memorize the hum.

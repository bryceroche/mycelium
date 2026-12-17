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

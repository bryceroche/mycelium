# Two trees, step 2: step recognition: can the text name which of the 32 steps is happening? (zero-GPU; pinned 12-18)

**Motivation:** the motif census: 32 one-step motifs (M1 = op + argument kinds + result kind) compose 100% of test problems;
problems are ~3.4 steps. The data's own word split put each / than / more / half / twice / total / times on the transformation
plane. This read asks whether those words, read AT the step, name the step.

**Neon's heads-up, adopted:** two kinds of steps must be tracked separately: LEAF steps (both arguments are numbers printed in
the text) and CHAIN steps (one or both arguments are results already in the notebook). Reported by argument kind: (g,g) leaf,
(d,g)/(g,d) mixed chain, (d,d) pure chain.

## The instrument (scripts/audit_steps.py)
- **Unit:** each rel factor of each gold graph (train 2,?? problems / test 585+; all steps).
- **Wiring is ORACLE here:** the read is given which numbers feed the step (the gold args). "Which numbers feed it" is a
  separate read; this one isolates "which step".
- **Text features (transformation plane, no learned codes):** for each GIVEN argument, at every mention of its value: the words
  within +-4 tokens, tagged by port (a0 / a1) and side (L / R); if both arguments are given: the bridge words between their
  nearest mentions; the question's words (after q_tok) tagged q; numbers written as #. Concept-plane words are NOT removed by
  hand: the classifier weighs them.
- **Structure features (from the graph, known once the wiring is):** argument kinds and result kind (that IS M1 minus op),
  and the step's depth.
- **Targets:** OP (add / sub / mul / div) and M1 (the 32).
- **Arms:** STRUCT (structure features only: the prior), TEXT+STRUCT. Sparse logistic regression; C in (0.1, 0.3, 1, 3) chosen
  by train GroupKFold(5, by problem) accuracy; test accuracy reported overall and by argument kind.

## The fire rule
- **STEPS GO:** TEXT+STRUCT OP accuracy >= STRUCT + 0.15 on test overall, AND >= STRUCT + 0.10 on mixed chain steps. The text
  names steps; the next reads are wiring (which numbers feed which step) and the notebook (pure chain steps).
- **NO:** under +0.05 overall. **Else:** mixed.
- **Descriptive:** per-kind accuracies; the confusion between ops; the top-weighted words per op.

## VERDICT (12-18): MIXED by the rule (OP +0.138 overall, bar +0.15; mixed chain +0.195, bar +0.10). The words name the steps
Steps: train 8,647 / test 2,189 (leaf 856, mixed chain 974, pure chain 359).
| target / arm | test | leaf (g,g) | mixed chain | pure chain (d,d) |
|---|---|---|---|---|
| OP / STRUCT (prior) | 0.498 | 0.551 | 0.374 | 0.710 |
| OP / TEXT+STRUCT | **0.636** | 0.666 | **0.569** | 0.749 |
| M1 (32) / STRUCT | 0.502 | 0.551 | 0.382 | 0.710 |
| M1 (32) / TEXT+STRUCT | 0.637 | 0.685 | 0.560 | 0.735 |
Top-weighted features per op (TEXT+STRUCT), unedited:
- add: more, altogether, total, another, left, than, twice. - sub: less, fewer, left, remaining, difference, already, than.
- mul: times, each, per, dozen, as, weeks, days, hours. - div: half, into, every, average, each (question), order=rev.
Confusions (test, true -> predicted): div -> mul 124 of 364; sub -> add 105 of 333; mul -> add 115 of 781.
- **MIXED:** +0.138 overall misses +0.15 by 0.012; the mixed-chain bar is cleared (+0.195). The chain steps (Neon's point) are
  where the text adds most: the structure prior is weakest there (0.37) and the words lift it to 0.57.
- **The finding (Claude, labelled): the remaining errors are DIRECTION, not vocabulary.** "each" / "per" mark both mul and div;
  "more" / "than" mark both add and sub. The word is right; which argument plays which role around it decides the op ("4 per
  pack, 12 bulbs" -> div; "4 per pack, 3 packs" -> mul). That is the binding theorem at the step, and Neon's direction guardrail
  (12-17): a step is a word BOUND to roles, and a bag of window words cannot see the binding. The pure chain steps sit at 0.75
  from structure alone, with almost no text: they need the notebook (what the earlier result IS), not more words.
- **Next (Claude's gut, labelled):** step recognition with roles: read each step as (operator word, its role toward a0, its role
  toward a1, the unknown's position: what the question asks for), and the wiring read (which numbers feed which step).

## Amendment A (12-18, pinned before the read): steps with roles and units (concept tree meets transformation tree)
(scripts/audit_steps_roles.py; same steps, folds, C grid, oracle wiring.) Neon's dimensional-analysis point adopted: "per"
narrows to {mul, div}; whether the other argument carries the rate's denominator or numerator unit decides which.
- **Units (from text, no lists):** a given's UNIT = the first alphabetic word after its mention within 3 tokens; a given is a
  RATE if "per" / "each" / "every" / "a" / "an" follows within 3 tokens, and its RATE DENOMINATOR = the word after that marker.
  The QUESTION UNIT = the first alphabetic word after "many" / "much" in the question (else the question's last noun-slot word).
- **The notebook tag (the register, typed):** a derived argument carries the units of the givens beneath it in the gold graph
  (its producer subtree, as a set), so a chain step sees WHAT its notebook values are, not only that they exist.
- **Role features:** per port: unit, rate flag, rate denominator; pairwise: same-unit, a0's unit = a1's rate denominator and
  vice versa, a0's unit = a1's unit-of-rate (numerator side: the rate's own unit); question unit = either argument's unit / rate
  denominator; mention order (a0 before a1).
- **Arm ROLES** = TEXT+STRUCT + role features. **ROLES GO:** OP test >= TEXT+STRUCT (0.636) + 0.05 AND div->mul confusions cut by
  >= 1/3 (124 -> <= 83). **NO:** under +0.02. Else mixed. Reported by step kind (pure chain: does the typed tag help?).

## Amendment A VERDICT (12-18): MIXED (+0.029: 0.636 -> 0.665); the direction errors did NOT move (div->mul 124 -> 125)
| arm | test OP | leaf | mixed chain | pure chain | div->mul | sub->add | mul->div | add->sub |
|---|---|---|---|---|---|---|---|---|
| TEXT+STRUCT | 0.636 | 0.666 | 0.569 | 0.749 | 124 | 105 | 83 | 61 |
| ROLES | 0.665 | 0.686 | 0.616 | 0.749 | 125 | 109 | 79 | 66 |
- **MIXED:** +0.029 (bar +0.05; NO under +0.02); train OOF agrees (+0.035). The gain sits in the mixed chain steps (+0.047); the
  pure chain steps did not move (the typed notebook tag added nothing as built).
- **The dimensional-analysis test was NOT cleanly made (Claude, labelled; why the confusions stayed):** the top role features
  show the unit extractor reading function words as units (unit=the / of / as / more / to / in): "the first word after the
  number" is often not the noun ("5 more", "3 times", "2 of the"). Units were mostly not found, so the rate/denominator match
  rarely fired. A noun detector without a hand list is the missing organ, and the data already offers one: the concept plane.
- **Amendment B (next):** UNIT = the first word after the mention that lives on the CONCEPT plane (low template-information
  s(w) from the 12-18 split, or rare), i.e. the concept tree supplies the units the transformation tree's operators need.

## Amendment B (12-18, pinned before the read): units from the concept plane
(scripts/audit_steps_roles.py with STEP_UNITS=concept; everything else as Amendment A.) s(w) = the out-of-fold-free train MI of
the word with T-BAG (audit_retrieval_tp.mi_weights on all train problems; labels from train only). A word is CONCEPT-plane if
alphabetic and (document frequency < 5, or s(w) below the median s of words with df >= 5). UNIT = the first concept-plane word
within 4 tokens after the mention (skipping rate markers); RATE DENOMINATOR = the first concept-plane word within 3 tokens after
the rate marker; QUESTION UNIT = the first concept-plane word after "many" / "much". Bar as Amendment A (vs TEXT+STRUCT 0.636:
GO >= +0.05 and div->mul <= 83; NO under +0.02).

## Amendment B VERDICT (12-18): NO (+0.0005: 0.6364 -> 0.6368); surface units do not decide direction
| arm | test OP | leaf | mixed | pure | div->mul | sub->add | mul->div | add->sub |
|---|---|---|---|---|---|---|---|---|
| TEXT+STRUCT | 0.636 | 0.666 | 0.569 | 0.749 | 124 | 105 | 83 | 61 |
| ROLES, concept-plane units | 0.637 | 0.664 | 0.571 | 0.752 | 119 | 99 | 94 | 57 |
The extractor now finds nouns (728 concept-plane words; units like ml, machines, cartons, fleas), and the structural pair
features take the expected signs (same_unit -> add; u0 = den1 and rate flags -> mul), but they do not move accuracy: the weight
goes to memorised noun identities. Errors trade between the inverse pairs (div->mul 124 -> 119, mul->div 83 -> 94). NO.

## Descriptive, unpinned and labelled as such (12-18, read after both verdicts): the alternation lever
TEXT+STRUCT OP, test, oracle wiring: top-1 0.636, **top-2 0.848** (leaf 0.874, mixed 0.801, pure 0.916). Problems with EVERY
step right: top-1 0.285, **every step within its top 2: 0.624**, at a mean of 2^steps = 20.6 op assignments per problem.
- **Claude's reading (labelled):** the reader narrows each step to its inverse pair, and the inverse pair is exactly what a
  symbolic check can decide: execute each assignment and see which one yields a consistent world (non-negative, integral where
  counts are, the question's quantity). Neural proposes the pair; symbolic disposes. That is the ALTERNATION RULING, and the
  direction errors are its natural job, not the reader's. Next read (to pin): the beam + solver census (oracle wiring): execute
  the top-2 beam, rank by reader score among the consistent candidates, measure answer accuracy; then remove the oracle wiring.

# Two trees, step 6: the BINDING STEP READER (BSR): the first two-trees GPU build, both clocks wired (pinned 12-18, before any run)

**Bryce (12-18):** "word given. and dont forget to wire both clocks in." **Source of the form:** the CPU census arc of 12-18
(retrieval, motifs, steps, roles, beam, witnesses, wiring): 32 steps compose every problem; the remaining gaps (direction 0.636
-> top-2 0.848; wiring 0.567) are both ORDERED BINDING: which quantity attaches to which, through which word, in what order.
Neon's three guardrails adopted: (1) the notebook is in the loop (chain steps read typed notebook slots); (2) no F2B trap: ONE
frozen code per word shared by every role, roles enter by binding, no per-role word weights; (3) the bar is end-to-end executed
answers against the frozen Prism (F2X, C = 0.001, pass 1: 0.1658 / 0.1641), with a 5-given column Prism cannot score.
**Claude's gut (labelled):** the unit-match that the CPU roles read could not use (it memorised nouns) is a CONJUGATE BIND here:
code(x) * conj(code(y)) is 1 when the words are the same and noise otherwise, whatever the word: a word-agnostic "same unit"
that generalises to unseen nouns. Dimensional analysis as interference.

## The form (scripts/run_bsr.py; pure-BT compliant: §11 checklist below)
- **Reader side (frozen, no learned embedding):** every word owns a FROZEN unit phasor (P = 512; seeded by a hash of the word, so
  test-only words get codes too); numbers in text are '#'.
- **PRIME CLOCK (address / when):** frozen prime stamps (pure_bt.prime_stamp_angles, gears 3 5 7 11 13). A given's WINDOW BUS =
  sum over offsets o in [-4, 4] \ 0 of stamp(o) * code(word at m + o), over every mention m (superposed). The BRIDGE BUS between
  two givens = their in-between words stamped by position from the left mention (<= 8). The QUESTION BUS = question words stamped
  by position (<= 12). Each slot carries an ADDRESS stamp (a given: its first mention's token index; a notebook slot: 200 + k);
  a pair reads its RELATIVE address stamp(pos_a) * conj(stamp(pos_b)) (order and distance, by the clock).
- **LOG-10 CLOCK (scale / altitude):** a given's MAGNITUDE = the 12-digit register (Amendment D of Prism Form 1: frozen digit codes
  bound to frozen decade codes 10^-4 .. 10^7, superposed, unit-normalised). ALTITUDE = the slot's depth in the computation (given
  0; a notebook result 1 + max of its operands), coded on a base-10 gear (plane j: angle 2 pi h_j depth / 10, h_j = 1 + j mod 9).
- **Slot content (a wave packet: prime + log-10 + level):** given: unit(rho_W * window bus + rho_V * magnitude) * altitude(0).
  NOTEBOOK slot (message passing, Neon's guardrail 1): unit(op_code * (rho_0 * content(arg0) + rho_1 * content(arg1))) *
  altitude(depth): a result carries what it was made of and how. All rho and op codes FROZEN.
- **Match terms (the conjugate bind):** for an ordered pair (a, b): mu[o, o'] = max over the words a carries at offset o and b
  carries at offset o' (o, o' in {-2, -1, +1, +2, +3}; a notebook slot carries the union of its operands' words per offset) of
  Re mean(code(x) * conj(code(y))); and mu_q[side, o] = the same against the question's words. 35 scalars, each riding a frozen
  role code: sum_k mu_k * rho_k.
- **The pair packet:** z0 = unit(phi_A * c_a + phi_B * c_b + phi_BR * bridge + phi_Q * question + phi_M * (sum_k mu_k rho_k) +
  phi_D * relative address), phi_* LEARNED unit phasors (binding with a learned phase: elementwise, no matrix).
- **Breaths:** 3 weight-tied breaths, state REPLACED: z <- unit(z0 * M(z)), M = 16 complex Householder reflections + a diagonal
  phase (pure_bt._CRefl): no dense matrix, no MLP, no residual.
- **Scores (vs FROZEN codes only):** s(pair, op) = tau * Re mean(conj(opcode_op) * M_out(z)), ops add / sub / mul / div (sub and
  div ordered a0 = a, a1 = b). No learned content is scored against learned content.
- **Loss (local, step-validating; no global answer loss):** teacher-forced over the gold steps: at each state (givens + the gold
  results so far), softmax over every ordered slot pair (a = b allowed) x 4 ops; target = the marginal over the VALID set (every
  gold step not yet done whose operands are ready; add / mul in both orders).
- **PLACEBO BSR0:** identical, mu = 0 (no conjugate match terms).
- **Training:** Adam lr 3e-3, batch 64 states, 6,000 steps; 10% of train problems held out as dev; the checkpoint with the best dev
  teacher-forced loss (every 500 steps) is the one evaluated. Init seeds 1 and 2; frozen codes fixed (seed 20261218).
- **Decode (alternation; neural proposes, symbolic disposes):** beam 8 over (pair, op) steps; each step is EXECUTED exactly
  (Fractions; division by zero kills the branch) and written back as a notebook slot; a branch stops when every given has been
  used and exactly one result is unconsumed (cap 10 steps); among finished branches the highest-scoring CONSISTENT one (all values
  non-negative, integral answer) wins, else the highest-scoring.

## Witnesses (must pass before the GPU run; scripts/run_bsr.py --witness)
- W1 harness: forcing the gold steps (in gold order), the decoder's stop rule fires and the executed answer equals gold on
  >= 0.95 of test problems (the census: 104 of 3,164 problems have more than one unconsumed result, so ~0.967 is the ceiling).
- W2 conjugate match: same word -> mu = 1.000; different words: |mu| <= 0.25 for 99.9% of 100k random pairs (P = 512).
- W3 unitary: the reflection map preserves the norm within 1e-4.
- W4 forward parity: the tinygrad forward used in decode equals the training forward on 64 states (max abs diff 1e-4).
- W5 it can learn: on 64 train problems, teacher-forced valid-step top-1 >= 0.80 after 1,500 steps.

## Measured (test)
- End-to-end answer accuracy: on Prism's 585 problems (<= 4 givens with Juliet states), paired against frozen Prism F2X (C =
  0.001, pass 1) per seed; on all 649; on the 5-given column (64).
- Teacher-forced: valid-step top-1 (pair x op); op accuracy at the gold pair (CPU reader 0.636); first-pair TOP-1 on >= 3 givens
  (CPU 0.567).

## The fire rule
- **BSR GO:** end-to-end ANS >= Prism + 0.020 on the 585 set on BOTH init seeds (paired vs Prism's seeds 5 / 6 respectively),
  AND BSR >= BSR0 + 0.020 on both seeds (the conjugate match carries the gain).
- **NO:** BSR below Prism on both seeds. **Else:** mixed; gut decides, labelled.

## §11 checklist (as built; what is NOT in this form is stated)
- Zero dot products between learned contents (scores vs frozen op codes; matches are frozen-code vs frozen-code); zero RoPE;
  zero residual (state replaced); zero MLP; zero dense matrices (reflections + diagonal phases + learned phasors).
- Packets bind prime clock + log-10 clock + tree level (altitude): yes. Breaths weight-tied: yes.
- NOT in this form (stated): the 5 R&J couples as heads, the 6 x 60 degree tier rotation (the next form, per Neon), the snap,
  tree descent one level per breath. The concept / transformation trees enter as: slot contents (concept words, magnitudes) and
  the frozen op codes + notebook messages (transformation leaves). The alternation enters at decode (execute + write back).

## Amendment A (12-18, before any code ran): the transformation tree as a lookup table (where the vocabulary lives)
**Why (Claude, labelled, from a capacity count while writing the code):** the form above learns ~40k numbers (16-reflection maps,
a diagonal phase, six phasors). Reflections cannot hold a vocabulary: which words mean which op (each/per/half/more/left ...) is
FACT, and the constitution says where facts go: "overfit the Tree, regularise the reader". So the vocabulary moves into the
TRANSFORMATION TREE as a literal lookup table, built by MAP (each teacher-forced state's candidate pairs emit their role keys with
the pair's label) -> SHUFFLE (group by key) -> REDUCE (counts per label): Welford counts, exact in any order.
- **Keys (roles x words, never role x word x word: no cross join):** ("A", o, w) / ("B", o, w) for the words slot a / b carries at
  offset o (o in -2, -1, +1, +2, +3; a notebook slot carries its operands' union); ("BR", w) bridge words; ("Q", w) question words.
  Labels: none / add / sub / mul / div (the ordered gold pair's op; add and mul in both orders; every other available pair none).
- **Evidence:** E(pair, op) = mean over the pair's keys of log p(op | key), p smoothed toward the label prior (alpha = 2); keys
  unseen in the table are skipped.
- **Cross-fit:** train and dev states read tables built on the OTHER four folds (GroupKFold(5) by problem); test reads the table
  built on all train problems. (The Form 0e lesson: a table that saw the label trains the reader to trust it.)
- **Score:** s(pair, op) = tau_T * E(pair, op) + the BT score as pinned (tau_T learned). The BT carries the binding (clocks, the
  conjugate match, the notebook, the relative address); the tree carries the vocabulary.
- **Added descriptive arm TREE:** decode with the tree evidence alone (tau_T = 1, BT score 0): what the lookup table does by
  itself end-to-end. BSR0 (mu = 0) keeps the tree. Bars unchanged.

## Amendment B (12-18, after witness W1 fired, before any training): the stop rule
W1 read 422 / 649 = 0.650 (bar 0.95): "every given used and exactly one result unconsumed" also holds PART-WAY through problems
whose later steps reuse a result, so forced gold paths were cut short. Fix: a branch that satisfies the stop condition is
recorded as FINISHED and ALSO continues; among finished branches the winner is the CONSISTENT one with the highest MEAN step
log-probability (no bias toward short chains). The forced-path witness reads the finished item at the gold length. Bars unchanged.

## Witnesses (12-18): all pass
W1 0.650 FAILED as first built -> Amendment B -> 633 / 649 = 0.975 (bar 0.95). W2 same word |mu - 1| = 0; |mu| <= 0.25 for
1.00000 of 100k (bar 0.999). W3 max norm change 7.6e-6. W4 parity 0.0. W5 overfit 64 problems: teacher-forced top-1 0.996 (bar
0.80). (docs/artifacts/bsr_witness.json holds W2-W5 and the pre-amendment W1.) The chain fires: bsr s1, s2; bsr0 s1, s2; TREE.

## Amendment C (12-18, after killing the first chain at seed 1 step 3000, no verdict read): Bryce's single-key tree + the schedule
**The kill (Bryce, "i think we might want to kill and restart"):** seed 1 over-fit from its first checkpoint (dev loss 3.61 @500 ->
4.64 @3000; train 2.2), and the role x word table splits each word's evidence ~4.4 ways (5,201 words, 23,016 keys), Bryce's
"mini cross join" worry (one code per word, bind the role on the fly). Partial log kept in .cache/bsr_chain.log; no end-to-end
number was read.
- **Tree:** TreeSK (bsr_data.py): ONE entry per word: pooled label counts + a phasor memory sum ROLE(r) * OPCODE(op) (ops only:
  binding 'none' too buried the ops in crosstalk, 232k occurrences vs a P = 512 bus); role reads by conjugate unbind, shrunk
  toward the word's pooled counts. Chosen on DEV (held-out train problems, teacher-forced, tree alone), before any GPU run:
  role x word mean 0.049 / 0.508 (top-1 / op at gold pair); role x word naive-Bayes sum 0.056 / 0.463; single-key with 'none'
  bound 0.020 / 0.227 (crosstalk); **single-key ops-only 0.054 / 0.519 (adopted)**; pooled word counts with no roles 0.020 /
  0.479 (roles matter, and binding them on the fly keeps them).
- **Schedule:** Adam lr 1e-3 (was 3e-3), 3,000 steps (was 6,000), dev checkpoint every 250 (was 500). Everything else, the bars
  and the arms, unchanged. Witnesses re-run before the chain.
Witnesses after Amendment C (12-18): W1 0.975, W2 1.00000, W3 7.6e-6, W4 0.0, W5 0.996: all pass; the chain fires.

## Amendment D (12-18; chain 2 killed by Bryce after seed 1's teacher-forced test read, before its end-to-end decode): distance on the log-10 clock
**Recorded from the killed chain (seed 1, Amendment C form, dev-best checkpoint):** teacher-forced TEST: valid-step top-1 0.144,
op at the gold pair 0.531 (CPU reader 0.636), first pair on >= 3 givens **0.322** (CPU text reader 0.567; nearest mentions alone
0.525). No end-to-end number was read. Dev loss best near step 1,000 (3.60), then rose (3.81 at 3,000).
**Diagnosis (Claude, labelled):** the pair is chosen worse than "pair the closest numbers", the strongest cue the wiring read
found. The relative address rides the PRIME clock, which is built for identity: coprime gears make every distance distinct, but
distance 1 and distance 40 are not near or far to it, just different phase patterns. That is the two-clocks division of labour:
prime = WHICH (address), log-10 = HOW FAR (scale).
**The change (one term added; nothing else):** a seventh pair term, bound by its own learned phasor: ORDER(a before / after b) *
exp(i * OMEGA * log10(1 + |d|)), d = the slots' text positions (a given: its first mention; a notebook result: the later of its
operands' positions: the text frontier it has reached). OMEGA: per-plane frequencies with periods 0.5 to 8 decades (frozen).
Measured on the frozen code before any run: cos(d=1, d=2) 0.737, cos(1, 5) 0.398, cos(1, 40) 0.055; reversed order ~0.
New witness W6 (smoothness, as above). Bars, arms, schedule unchanged. Prep cache: .cache/bsr_prep_skd_P512.pkl.
**Held, per Bryce: prepared, not started.**

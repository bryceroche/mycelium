# Prism Form 1: the relational reader on GSM8K (first canonical front bookend) -- PREREG (design pin)

Pinned 2026-12-15 before any code or run. It is a design pin: the build follows this page. Nothing launches on GPU until the CPU
witnesses (FW) pass; Bryce's word (12-15, "word given for your choice") covers the launch once they do.
Theory lines:
- the canonical BT (§12 the Rainbow Prism reads typed structure; §13 the hexagon and the micro axes; §14 expansion = tree fan-out);
- the two trees grown by pure math (the WL census);
- the coarse-to-fine breath loss (Bryce 12-15);
- the bridge rule;
- the nursery loss (no global answer loss);
- §9: beam / search on the PARSE side, the solver as certifier.

## 0. What the zero-GPU reads fixed (all banked 12-15)
- **Text probes:** local lexical statistics read a numeral's round-1 role at +0.05 over majority (NB 0.539 vs MAJ 0.481), and its
  partner at AUC 0.644 (distance alone 0.633). The decision is relational.
- **Juliet headroom:** with oracle numerals and the root atoms, a median of 257 candidate answers survive the exact checks. Gold is
  among them in 0.911. Occam is never unique. The reader must supply about 8 bits.
- **WL census:** the targets descend in about 6 rounds. Rounds 0-2 are recurring atoms; round 3+ are per-problem slots.

## 1. The task
- **Fixture:** the GSM8K problems of the rel-DSL train rows (3,364). Split by sha1(pkey) % 5 (2,683 train / 680 test), as in the
  probes.
- **Oracle numerals:** the gold givens with mention spans. Finding the numerals is not part of Form 1.
- **Scope:** ≤ 5 givens.
- **Romeo's local targets:**
  - per given, its WL color at round 1 and round 2 (the Concept Tree descent; round-2 colors nest under round-1 by construction);
  - per given pair, whether they share a gold factor (the wiring).
- **Juliet:** enumerates candidate expressions over the givens with the root atoms (scripts/audit_juliet_headroom.py: every given
  used, at most one reuse, positive intermediates, positive-integer answer).
  - Each candidate is mapped to its rel-DSL graph (sub / div as add / mul with the result swapped, the GSM8K encoding).
  - From that graph we read the candidate's implied round-1 / round-2 colors and its implied pair wiring.
- **The answer:** the candidate maximizing Σ log p(implied pair labels) + Σ log p(implied round-2 colors) under Romeo. Exact; no
  learned score on the answer.

## 2. The reader (canonical; reuses the NOBIAS primitives of scripts/run_rel_dsl_pure.py)
**Nodes, a typed structure built deterministically per problem (no learned weights):**
- TOKEN nodes: Concept Tree L0. A word is a codebook phase (learned lookup); a boundary is a fixed phase.
- MENTION nodes: one per given; the anchor is its log-10 decade phase plus a mention flag.
- One QUESTION node: the last sentence.
- PAIR nodes: one per given pair; the candidate wiring, i.e. the Transformation side's fan-out at the root.

**Edges (problem-given):**
- token -> mention: tokens within ±6 of a mention, prime-clock stamped by signed offset;
- token -> question: question tokens;
- mention -> pair: both members;
- question -> mention.

**Breath:** the bus-honest phase-binding breath of form 4+:
- role bind -> bundle -> exclude self -> conjugate unbind -> bind anchor -> unitary;
- Householder reflections + diagonal phase; state replaced each breath.

**Six breaths on the hexagon, U -> UM -> M -> MS -> S -> SU:**
- U: token -> mention messages.
- M: mention <-> pair messages.
- S: Juliet's write-back. For the current top candidates, the given pairs every surviving candidate agrees on are stamped KNOWN in
  the pair anchors, and pairs no candidate uses are stamped DEAD. These are certificates, never values.
- Each corner opens exactly its two message families.

**Scores, only against a frozen code** (the NOBIAS readout):
- the mention's round-1 / round-2 color via codebook phases of the colors;
- the pair's wiring via a frozen kappa.

**The coarse-to-fine loss (Bryce):**
- breaths 1-3 grade a mention at ROUND 1 by summing its predicted round-2 distribution over each round-1 subtree (one head);
- breaths 4-6 grade round 2;
- the pair loss is graded at every breath;
- no answer loss.

**The waist:** after breath 3 the mention state is snapped to its nearest round-2 atom code (straight-through). This is the
discrete codebook waist, about 8 bits.

**Arms:**
- **F1:** as above.
- **F1-PLACEBO:** token -> mention edges re-drawn to a random mention of the same problem. Anchors, targets and Juliet unchanged.
- **F1-NOS:** the S corners write nothing (Juliet out of the loop).
- **NB-LOCAL (CPU, zero-weight):** the same Juliet selection scored by the probes' NB pair + NB round-2 models.
- **CTRL (descriptive):** a bilinear pair probe + a linear color probe on the frozen 8M student reader's token states at the mention
  positions. Fired only if the student states align to these texts (checked in FW). Never built forward.

**Seeds and budget:** 2 seeds (0, 1) per GPU arm, steps fixed in the witness phase before launch (the smoke picks only the
step count, from the train loss plateau on seed 0, never from test).

## 3. Witnesses (CPU, before any GPU; a miss blocks launch)
- **FW-1:** the candidate generator reproduces the banked headroom read on the test split (gold in A 0.911 over the same 595 problems).
- **FW-2:** the gold round-1 / round-2 colors equal scripts/census_wl_trees.py's.
- **FW-3:** the gold expression's implied labels equal the gold labels on every problem whose gold derivation fits the space.
- **FW-4:** splits are disjoint by problem.
- **FW-5:** the forward is scored with the trained forward (the 11-13 law), not a re-implementation.
- **FW-6:** the student-state alignment check for CTRL.

## 4. Bars (test problems; the number law: +0.020 or both seeds)
- **F1-ANS THE READER EARNS ANSWERS:** F1 end-to-end answer accuracy >= NB-LOCAL + 0.020 on both seeds. Prediction 45%.
- **F1-WIRE:** F1 pair AUC >= 0.70 on both seeds (distance floor 0.633). Prediction 50%.
- **F1-ROLE:** F1 round-1 accuracy at breath 6 >= 0.58 on both seeds (NB 0.539). Prediction 45%.
- **F1-ROUTE (placebo):** F1 - F1-PLACEBO >= 0.020 on F1-ANS, both seeds. The tokens' attachment to their own mentions carries it.
  Prediction 55%.
- **F1-LOOP (descriptive):** F1 vs F1-NOS on F1-ANS; Juliet's write-back inside the reader.
- **F1-DESCENT (descriptive):**
  - per-breath round-1 and round-2 accuracy (is the coarse-to-fine descent visible?);
  - severing breaths 1-3's mention states at breath 4 (do the early breaths do work: the headroom corollary).
- **Ceiling (descriptive):** the share of test problems where gold is in Juliet's candidates (~0.91) bounds F1-ANS.

## 5. Flags (not resolved here)
- **The word codebook is a learned lookup** (as NOBIAS's op / role phases are). Under §12 a token as a typed symbol is the Concept
  Tree's root. Bryce has not ruled on the §12 input flag explicitly; this pin proceeds on that reading and the flag stays open.
- **Oracle numerals and at most one reuse:** Form 1 measures reading the WIRING, not finding the numbers.
- **The 5 Romeo-Juliet couples, the Pilot and the 4-beat cycle are not in Form 1.** Single couple, 3-beat breath (as the rel-DSL
  engine).

## 6. Amendment A (12-15, before any code or read): the cube and the tight core (Bryce's two gut calls)
Nothing has been built or measured. This amendment tightens the design and adds a witness. No bar moves.

**A1. The hexagon is the cube seen corner-on (checked numerically).**
- The 8 tiers are the corners of the cube {0,1}^3 over (U, M, S). Looking down the body diagonal 000 -> 111, the empty tier and the
  anchor (tier 7) coincide at the center. The other six corners form a regular hexagon at 30/90/.../330 degrees in the order
  U(100) -> UM(110) -> M(010) -> MS(011) -> S(001) -> SU(101).
- One 60-degree step is the cube's rotoreflection S6 (a cyclic permutation of the axes, then a complement). It is a symmetry of the
  cube, and it alternates single-concept corners with two-concept corners: the macro/micro weave.
- Opposite breaths are bitwise complements, like the Rubik's opposite faces: U|MS, UM|S, M|SU. Breaths k and k+3 never share a
  concept and together cover all three.
- In the pinned order, the first half (U, UM, M) contains no S corner, so it is Romeo alone. Every second-half corner (MS, S, SU)
  touches S, so Juliet is in the loop. The waist sits at the half-turn. F1-LOOP / F1-NOS read exactly this split.

**A2. The tight core: the waist covers every state that crosses breath 3 -> 4.**
- Hole in the pin: §2 snaps only the MENTION states. PAIR states are written in breaths 2-3 (UM, M) and read again in breath 4
  (MS), so continuous information can travel around the waist through the pair lane. That is a bypass, which the residual-seal
  law forbids.
- Fix: after breath 3,
  - mentions snap to the nearest round-2 atom code (as pinned);
  - pairs snap to the nearest frozen wiring code (wired / unwired), with the radius reset to 1 so no continuous channel survives;
  - token states are static inputs that no breath writes, so they carry nothing from breaths 1-3 (FW-7 asserts this).
- Gradients cross the snaps straight-through, as pinned.
- The F1-DESCENT sever read severs BOTH lanes (mentions and pairs) at breath 4.

**A3. New witness FW-7 (core tight; blocks launch like FW-1..6).** At random init on 64 fixture problems, perturb every
pre-waist mention and pair state by noise that stays inside its snap cell. The breath 4-6 states and all breath-6 scores must be
bit-identical. Also assert that no breath writes a token state.

## 7. Amendment B (12-15, before any code or read): EMA as thermal ballast; forward-normal-form targets
Nothing has been built or measured. No bar moves.

**B1. Weight EMA (training-side ballast, allowed).** Every GPU arm keeps an EMA of its weights (decay 0.999, bias-corrected).
The bars read the **EMA weights**. Raw-weight scores are descriptive only. This is decided now, so there is one look, not two.

**B2. The step-count rule gets ballast too.** §2 picks steps "from the train loss plateau on seed 0". The plateau rule is
pinned now: take an EMA of seed 0's train loss with a half-life of 200 steps. Stop at the first multiple of 500 where that EMA
improved by less than 1% over the previous 1000 steps. Cap 20000. Train loss only, never test.

**B3. No EMA inside the forward pass.** A running average of state across breaths is a gated residual stream. The PURE BT ruling
(state replaced each breath) forbids it within a half, and FW-7 would catch it across the waist. Ballast lives in the weights
(B1) and in the Tree's Welford statistics, never in the breath state.

**B4. Targets on the forward normal form (FNF).** Audit before code: 2,325 / 3,226 GSM8K gold graphs with <= 5 givens contain
at least one factor solved for an ARG rather than its result (e.g. a/b written as mul(x, b) = a; a-b written as add(x, b) = a).
WL colors on the raw graph encode the annotator's direction choice, which no candidate expression can reproduce. That would fail
FW-3 by construction and put annotator noise into Romeo's targets.
- **FNF:** orient every factor by the variable that forced propagation solves with it, as follows.

  | written | solved for | FNF |
  |---|---|---|
  | add(x, b) = a | x | sub(a, b) = x |
  | mul(x, b) = a | x | div(a, b) = x |
  | sub(x, b) = r | x | add(r, b) = x |
  | sub(a, x) = r | x | sub(a, r) = x |

  FNF adds the label "div" for targets only; the contract and NOBIAS are untouched.
- **Round-1 / round-2 targets** = census_wl_trees.py's wl() applied to the FNF graph.
- **FW-2 becomes:** the FNF graph solves to the same values as the raw graph on every problem, and wl() on FNF is deterministic.
- **Pair labels** (do two givens share a factor) are unchanged by FNF, because orientation does not change a factor's variable set.
- **Associativity is not normalized.** (a+b)+c vs a+(b+c) stays the annotator's choice. Juliet enumerates both trees, so the gold
  form is always in the space; Romeo's round-2 targets keep this noise. The build reports how much (descriptive).

**B5. F1-ROLE re-anchored to FNF (same margin; written before any NB number on FNF exists).** The pinned absolute bar of 0.58
was the raw-graph NB of 0.539 plus 0.041. FNF changes 37.5% of the givens' round-2 colors (fixture build), so that anchor is
stale. The bar becomes: **F1 round-1 accuracy at breath 6 >= NB-LOCAL's round-1 accuracy on FNF + 0.040, on both seeds.**
The prediction stays 45%.

**Fixture build (12-15; scripts/build_prism_fixture.py -> docs/artifacts/prism_fixture.json): FW-2 PASS, FW-4 PASS.**
- 3,164 problems: 2,515 train / 649 test. Excluded: 138 with more than 5 givens, 62 with a given that has no text mention.
- FNF evaluates to the raw values 3,164 / 3,164. wl() on FNF is deterministic and invariant to relabelling.
- No pkey or text appears on both sides of the split.
- Train has 85 round-1 and 262 round-2 colors. 1.2% of test givens carry a round-2 color unseen in train.

**B6. Juliet with labels (12-15, before any model code).**
- **Division roles.** wl() roles for div are num / den. Without them a/b and b/a imply identical labels and would tie on every
  score. Targets use census wl + this one change (scripts/prism_juliet.py wl2); the fixture was rebuilt with it (FW-2 / FW-4 still
  PASS; train 102 round-1 / 282 round-2 colors).
- **Signatures instead of expressions.** A given's round-2 color depends only on its 1-hop factors and the round-0 kinds of
  their vars. A candidate's labels are therefore a function of its leaf records: one per internal node with a leaf child, (op,
  left kind, right kind, result kind U/UQ). The DP enumerates (value, signature) per multiplicity vector. This is exact under
  max-over-expressions scoring.
- **Precompute.** Every fixture problem's distinct label signatures go to .cache/prism_f1_juliet (not in git); the GPU scores them
  by gather.
- **Truncated problems.** Problems the value CAP truncates (as in the headroom read) are out of the F1-ANS denominator, and their
  S corners write nothing. The local bars (WIRE / ROLE) use every test problem.
- **FW-3 split into:**
  - FW-3a: implied labels of the gold tree equal the fixture labels.
  - FW-3b: on golds inside the space, the gold signature is enumerated.
  - FW-3c: on every problem with <= 3 givens, the DP equals explicit enumeration of every expression tree.
- **First run, recorded (a witness doing its job):** FW-1 PASS and FW-3a PASS (0 / 2,486), but FW-3b missed 743 / 2,267. Cause:
  the DP dropped one child's records whenever both children of a node were internal. The values were unaffected (FW-1); the labels
  were wrong. 322 of the 743 were golds outside the space, which FW-3b now excludes. Fixed, FW-3c added, rerun from scratch.

**B7. Labelled Juliet on problems with <= 4 givens (12-15, before any model code).**
- Cost read: the label states of one five-given problem run to about 300k, taking more than 15 minutes and over 6 GB of CPU
  memory. A four-given problem takes 1.4 s.
- Juliet's labelled candidates, the S-corner certificates and F1-ANS therefore cover test problems with <= 4 givens that the
  value CAP does not truncate. Five-given problems stay in the fixture for the local losses and for WIRE / ROLE; their S corners
  write nothing, exactly as for truncated problems.
- NB-LOCAL and the ceiling use the same denominator.
- Scope, measured: the value CAP already truncates 63 of the 64 five-given test problems (the headroom read excluded them too).
  B7 therefore removes exactly 1 test problem from F1-ANS. The F1-ANS denominator is 585 test problems.

**FW-1 / FW-3 read (12-15; scripts/audit_prism_juliet.py -> docs/artifacts/prism_juliet.json): PASS.**
- FW-1: candidate value sets equal the headroom enumerator's on every problem, and the truncation flags agree (296 truncated).
  Gold-in-A is 0.9113 over 586 test problems (banked: 0.9109 over 595; the 9 missing problems are the fixture's unmentioned-given
  exclusions). On the 585 F1-ANS problems it is 0.9111.
- FW-3a: the gold tree's implied labels equal the fixture labels on 2,486 / 2,486 fitting problems.
- FW-3b: the gold label state is enumerated on 1,939 / 1,939 in-space problems.
- FW-3c: the DP equals explicit expression enumeration on 1,989 / 1,989 problems with <= 3 givens.
- Label states per problem: median 1,485, max 59,310. 193 MB in .cache/prism_f1_juliet (not in git).
- FW-5, FW-6 and FW-7 need the model code. They come next.

## 8. Amendment C (12-15, before any reader code): connecting to the clocks (Bryce's gut call)
The pin was checked against NOBIAS's clock code (scripts/run_rel_dsl_pure.py, mycelium/wave_v3/pure_bt.py). There were three
disconnects. No bar moves.

**C1. The log-10 clock was missing from the "Prism".**
- In NOBIAS, log-10 is the prism: the anchors are band-limited on the graph Laplacian's decade bands (red [0, 0.1), green
  [0.1, 1), violet [1, 2]), and the breaths walk them coarse -> fine.
- Form 1's pin used log-10 only as each number's decade phase. It had no band-limited anchors, so coarse-to-fine lived only in the
  loss.
- Fix: the anchors are band-limited on the reader graph (token, mention, question and pair nodes; edges as pinned).
  - BANDS, n_bands_seen and the band projectors are imported from run_rel_dsl_pure.py, not re-implemented.
  - With NB = 6, breaths 1-6 see 1, 1, 2, 2, 3, 3 bands.
- The optics open green at breath 3, while the grading switches to round 2 at breath 4. These are two clocks with two jobs, kept
  as NOBIAS's formula. The per-breath descriptive read will show how they interact.

**C2. The prime clock was used twice on the same codes.**
- The pin stamps token -> mention edges by signed offset. NOBIAS stamps each known fact with the breath it became known (slot 0 =
  given). Taking both from slot 0 makes an offset of k and a certificate from breath k the same code (|cos| 1.0).
- Fix: one table, prime_stamp_angles at P = 256, with disjoint slots: slots 0-6 are breath stamps (NOBIAS's convention) and slots
  7-19 are offsets -6..+6.
- Measured |cos| at P = 256: cross-family max 0.329; within-family max 0.225.
- The KNOWN / DEAD certificates written at S corners now carry the stamp of the breath that wrote them; the pin left them
  unstamped. This is NOBIAS's notebook form (wave packet = clock x state).
- Flag for Bryce: the atoms ruling says rotors own disjoint planes; the PURE BT ruling says one prime clock for address and when.
  This amendment takes one clock with disjoint slots. Disjoint planes would give zero cross-talk at half the planes per family.

**C3. The breath index reaches the shared operator only through the clocks and the masks.**
- It comes only through the band-limited anchors, the stamps, and the structural corner masks (which message families are open).
- No parameter is indexed by breath. The code asserts this.

**C4. The clocks and the waist.**
- The anchors and stamps are functions of structure and breath index, never of state, so they cross the waist as clocks, not
  leaks.
- The S corners (breaths 4-6) all come after the waist, so no certificate crosses it.
- FW-7 is extended: under the pre-waist perturbation, the anchors and stamps must also be bit-identical.

## 9. Amendment D (12-15, before any reader code): the number's digits on the log-10 clock (Bryce's "12 digits")
No bar moves.

**D0. What the pin gave the reader about a number.** Only its decade phase plus a mention flag. Measured on the fixture's 10,539
givens: every one is an integer below 10^4 (decades 0 / 1 / 2 / 3: 5,722 / 3,805 / 840 / 172), and none is a fraction. That is
the rung-1 selection: the rel-DSL rows hold the integer-valued GSM8K problems. So the decade gives the reader about 2 bits per
number. It cannot tell 12 from 60 from 24, or 7 from 3, and those constants are role cues: dozen, minutes, hours, days.

**D1. A 12-digit register.** The mention anchor becomes the number written as digits on the log-10 clock:
- Positions 10^-4 .. 10^7: 4 fractional and 8 integer slots, 12 in all. Every fixture value fits, as do cents-to-millions values
  for the rungs after this one.
- The anchor is unit(sum over positions p from the leading digit down to the last nonzero digit, and at least to 10^0, of
  digit_code[d_p] x decade_code[p]) x the mention flag.
- digit_code is 10 frozen phase vectors. decade_code is 12 frozen phase vectors: the log-10 clock, digit position = altitude.
  Both come from a seeded generator (as NOBIAS's kappa), not learned, and do not overlap the prime stamp table.
- Consequences: 60 and 6 differ, because the decade sets differ. 12 and 13 share their tens slot, so they are partly similar.
- No values enter the breath state from the solver; this is input, read once as a typed symbol (the §12 reading).

**D2. NB-LOCAL gets the same information.** Otherwise a win over NB could come from the digits rather than from reading. Its
round-2 and pair models gain the exact numeral as a feature (val:<v> per mention, and both values per pair) next to the decade.
This is written before any NB-on-FNF number exists.

**D3. The other readings of "12", recorded, not built.**
- The hexagon corners sit at the odd hours of a 12-hour face.
- The cube has 12 edges: the 6 hexagon edges are the breath transitions, and the other 6 join the anchor 111 to UM / MS / SU and
  the empty corner 000 to U / M / S. So the anchor tier is adjacent to every paired breath (2, 4, 6).
- 12 = lcm(6 breaths, 4 beats); the 4-beat cycle is not in Form 1.

## 10. Amendment E (12-15, before the reader code runs): flags closed; certificates obey the bridge rule; build details
No bar moves.

**E0. Flags closed** (Bryce 12-15: "you dont need permission from me -- I trust your judgment"):
- §12: a token is a typed symbol with a learned codebook phase (a lookup, as NOBIAS's op phases).
- Prime clock: one table with disjoint slots (Amendment C2).

**E1. Certificates obey the bridge rule ("only a proof crosses hard").** The pin's "pairs every surviving TOP candidate agrees
on" is a hard write derived from soft scores, which is not a proof. Replaced by the notebook's commit form (neural proposes,
symbolic disposes):
- At each S corner, Romeo COMMITS the uncommitted given pair his previous breath reads most confidently (largest |p - 0.5|):
  wired if p > 0.5, else unwired.
- Juliet keeps the candidates consistent with all commits so far. Every pair that is wired in all of them is stamped KNOWN, and
  every pair wired in none is stamped DEAD. Given the commits, these are exact.
- If no candidate is consistent, that is a proof. The commit is flipped, and the flipped pair is stamped by that proof.
- Juliet needs only each problem's distinct pair bitmasks for this (at most 2^10), so it runs in-graph with fixed shapes and no
  gradient.
- F1-NOS: no commits, no certificates.
- The answer rule is as pinned: argmax over ALL label states, using the breath-6 readout. Commits act only through what Romeo
  reads.

**E2. Message families and corners.**
- U = token -> mention, and question -> mention. The question node is a bundle of the question tokens' anchors; it holds no state.
- M = mention -> pair.
- S = pair -> mention. At S corners, pair anchors carry the stamped certificates; once written, a certificate stays.
- A node with no open incoming family in a breath keeps its state; it is not summed into anything.
- Tokens are static (their anchors only). FW-7 asserts nothing writes them.

**E3. Readouts, all against frozen codes.**
- Round 2: tau * Re<U_p(z_m), code_c> / P, with code_c frozen (seeded) per train round-2 color, plus one UNSEEN code.
- Round 1 = the subtree sum of round-2 probabilities (one head, as pinned).
- Pair: tau * Re<U_q(z_pair), kappa> / P as the logit of "wired".
- The waist snaps a mention to U_p^H code_argmax and a pair to U_q^H of the wired / unwired code (radius 1), straight-through.

**E4. Sizes.**
- Tokens kept: mention windows (±6) first, then question tokens. TMAX 72 covers the 99th percentile (69).
- Nodes per problem: 72 tokens + 5 mentions + 1 question + 10 pairs = 88.
- The band projectors depend only on structure, so they are precomputed once per problem.
- P = 256 (as NOBIAS). Words seen fewer than 2 times in train map to UNK (4,225 kept).

**E5. FW-6 gates CTRL only**, as §2's arm text says ("fired only if the student states align"). It does not gate F1.

## 11. Amendment F (12-15, before the reader code runs): route by kind (Bryce's "we are misrouting messages from the clocks")
No bar moves.

**F0. The misroute, measured.** Measured on the reader graph of 300 fixture problems (median 44 nodes), with random distinct
content per node at P = 256. Amendment C band-limited the WHOLE anchor (word phases, digit registers, and the stamped
certificates on pairs) through the log-10 prism.
- Bands per problem (median): red 1 / green 21 / violet 21.5. The red band is only the trivial eigenvector.
- Effect of the band limit on content:

  | bands seen (breaths) | node keeps its own content | distinct tokens alike |
  |---|---|---|
  | 1 (breaths 1-2) | 0.136 | 0.919 |
  | 2 (breaths 3-4) | 0.694 | 0.116 |
  | 3 (breaths 5-6) | 1.000 | 0.055 |

- Breath 1 is the U (reading) corner, and it would have seen one averaged "word" everywhere.
- A certificate's prime stamp written at breath 4 would have leaked about 31% into its neighbours' anchors.
- NOBIAS never had this problem. Its anchors are structure only (form 8 removed the per-item symbols), and its stamps ride the
  notebook on the STATE side, never through the prism.

**F1. The routing rule.** Each kind of signal travels by exactly one road:
- **Log-10 prism (coarse-to-fine optics): STRUCTURE only.** The node-kind flags (token / mention / question / pair) are
  band-limited, as NOBIAS's flags are.
- **Content binds locally at its own node, after the band limit:** anchor_n(b) = unit(S_b @ flags)_n x content_n.
  - Content = the word phase (tokens), the digit register (mentions), the certificate code (pairs).
  - Content is never smeared.
- **Prime clock, local only:**
  - offset stamps bind on token -> mention edges (as pinned);
  - breath stamps bind into the certificate packet at the pair (the notebook form: clock x state);
  - neither passes through a projector.
- The coarse-to-fine schedule still governs what structure each breath sees. Every breath now sees every node's own content.

**F2. FW-8 (routing; blocks launch).**
- At random init, a node's anchor must keep its own content exactly. The test perturbs one node's content and requires every
  other node's anchor to be bit-identical, at every breath.
- A certificate's stamp must reach only its own pair's state.

## 12. Amendment G (12-15, before the reader code runs): activate the clocks (Bryce's "we need to activate the clocks")
No bar moves.

**G0. The clocks were passive.**
- The log-10 prism steps only every other breath (bands 1, 1, 2, 2, 3, 3).
- The prime "when" clock ticked only when a certificate was written: breaths 4-6, F1 arm only. In F1-NOS it never ticked at all.
- So the weight-tied operator could tell breath 1 from breath 2, 3 from 4, and 5 from 6 only by the corner masks. That breaks the
  T6 ruling's "every gear turns every tick", and the constitution's "rotate the queries, not the planes; the clock lets the model
  orient itself across the six breaths".

**G1. The rotating frame (zero new parameters; a road, not a gain).** Every learned unitary acts at breath b in the frame of the
breath's prime stamp s_b (slot b of the one table):

  U_b(x) = conj(s_b) * U(s_b * x)

- This covers the mention, pair and readout unitaries.
- The diagonal phase commutes, so it cancels. The Householder reflections see the rotated input (effective v_b = v * conj(s_b)).
  So the same weights act differently each breath, and breaths stay weight-tied.
- The readouts rotate too ("heads may specialize"). This is how one tied readout grades round 1 early and round 2 late.
- The certificate stamps (slot b) and the frame (slot b) are one clock with one meaning: when.
- The frame is a function of breath index only, never of state, so FW-7 and FW-8 are unaffected.

**G2. FW-9 (clock alive; blocks launch).**
- At random init, with identical input state and masks, each unitary's output must differ between every pair of breaths, with
  minimum relative difference >= 0.05.
- The pre/post census of the frame's effect per breath is logged (the pre/post knob law).

**G3. Descriptive sever (zero extra training): F1-CLOCK0.** At eval, every frame is fixed to slot 0, giving the clock's removal
cost on F1-ANS and on per-breath round-1 / round-2 accuracy. Measured, not barred (the headroom corollary: read the bypass's cost).

**Reader witnesses (12-15; scripts/audit_prism_fw.py, random init, CPU -> docs/artifacts/prism_fw.json): FW-5, FW-7, FW-8, FW-9
PASS.**
- FW-5: the JIT eval path matches forward() to 1.2e-6; train mode vs eval mode differ by 0.
- FW-7, F1 and NOS arms: pre-waist noise moves the breath-3 readout by up to 2.7e-4, with real nodes staying in their cells.
  Breaths 4-6 are bit-identical and the certificates are identical. The first run's cell test also compared PAD slots, whose
  readouts are exact ties near 0, so it reported "same_cell false" while the post-waist outputs were bit-identical. The witness
  was fixed to real nodes only and rerun.
- FW-8: changing one token's word leaves every other anchor bit-identical at every breath (175 certificates written in the
  batch).
- FW-9: the breath frames differ by a minimum relative 0.31 across all unitaries.
- Still open: NB-LOCAL (CPU arm), FW-6 (gates CTRL only), and the seed-0 smoke for the step count (B2).

**NB-LOCAL read (12-15; scripts/run_prism_nblocal.py -> docs/artifacts/prism_nblocal.json; CPU, before any GPU arm reads).**
- NB-LOCAL F1-ANS = 0.0786 over 585 problems, so **the F1-ANS bar = 0.0986**.
- Round-1 accuracy on FNF: subtree-of-round-2 NB 0.4089, direct round-1 NB 0.4374. The anchor is the larger, so **the F1-ROLE
  bar = 0.4774**.
- NB round-2 accuracy 0.3047; NB pair AUC 0.6323 (the F1-WIRE bar stays 0.70).
- GPU speed smoke (60 steps, the eval path included): the pipeline runs end to end in about 2 min. Its scores are near init, as
  expected with the EMA weights.
- CTRL (descriptive, gated by FW-6) is DEFERRED. The 8M student's states are laid out per word over the gsmb bench texts, and
  aligning them to this fixture is separate work. CTRL gates no bar.

## 13. Amendment H (12-15, before any arm reads test data): the timing belt, the learning rate, the plateau rule's arming
No bar moves.

**What happened.** The first seed-0 F1 launch (B2 plateau rule, LR 3e-4) logged EMA train loss 5.637 at step 500 and 5.616 at
step 1000, against chance of about 5.7. The rule would have read that flat start as a plateau and stopped at step 1500, fixing
every arm at an untrained step count. The run was STOPPED before step 1500. No test number was produced or read.

**Diagnosis (train data only; scripts/diag_prism_f1_train.py, one fixed batch of 64 train problems):**
- The grad norm at init is about 3e4, concentrated in the word / flag / update phases. It comes from the per-plane
  normalizations; Adam is scale-invariant, so the clip only rescales it.
- At LR 3e-4 Adam moves a phase about 3e-4 rad per step. Overfitting the batch: 5.69 -> 5.63 in 200 steps.
- At LR 3e-3: 5.69 -> 5.45. At LR 1e-2: 5.69 -> 4.58, with round-1 CE 4.17 -> about 3.1.
- Breath 5 (the S-only corner) loses most of what was read: round-2 CE 4.16 (b4) -> 5.86 (b5) -> 4.74 (b6) at LR 1e-2. Recorded as
  descriptive; the pinned hexagon is kept.
- Speed: every unitary compiled to a fused kernel that recomputed the reflections' inner products at P x P cost per element
  (0.9 s/step). Two fixes, both exact:
  - the reflections' inner products are materialized (refl_m);
  - readouts pull the frozen codes back through U_b^H once (NOBIAS's adjoint pullback).
  Result: 0.31 s/step. FW-10 PASS: refl_m equals refl / refl_adj (max abs diff 0.0), and pullback equals push-forward (rel 7.5e-7).
  FW-5 / 7 / 8 / 9 re-PASS.

**H1. The timing belt (Bryce's "timing belt like on a car").** Four schedules were set separately:
- the prism stepped at breaths 3 and 5 (NOBIAS's formula at NB = 6);
- the waist sat after breath 3;
- the grading switched to round 2 at breath 4;
- Juliet entered at breath 4.

The prism ran on a 2-breath gear against the hexagon's 3-breath halves. The belt now puts them on one wheel: bands 1, 2, 2 | 3, 3,
3. The violet (finest) band opens on the same tooth as the waist, the round-2 grading and Juliet's entry (breath 4). Green opens
at breath 2, inside the coarse half.

**H2. LR 1e-2** for every GPU arm, chosen from the train-only diagnostic above.

**H3. The plateau rule arms only after the EMA train loss has fallen to <= 0.95 x its step-500 value.** After that, B2 applies
unchanged (the first multiple of 500 with < 1% EMA improvement over 1000 steps; cap 20000).

**Barcode (Bryce's gut; recorded, no change).** Each element maps to a part already built: the center guard is the waist; halves
told apart by parity are the per-breath clock frames; the check digit is Juliet's UNSAT flip; sharp bars rather than greyscale are
the codebook snap plus local content. Framing: the question node and relative offset stamps; there is no absolute position, by
design.

## 14. Amendment I (12-15, before any arm reads test data): the replaced state keeps its radius
No bar moves.

**What happened.** The seed-0 relaunch under Amendment H plateaued at EMA train loss about 5.31 (steps 2000-3000). A model that
learns only the label frequencies would score 3.42 on this loss (train entropies: round-1 2.35, round-2 3.275, pair 0.611). The run
was STOPPED at about step 3000. No test number was produced.

**Diagnosis.** The mention and pair updates normalized every plane to unit modulus, unit(anchor x U_b(rms(msg))). That erases the
radius, and the canon makes radius = confidence (the conjugate mirror rule). With frozen random codes, a unit-modulus state reaches
only sharp logit patterns, so a broad posterior over 283 round-2 codes cannot be expressed. NOBIAS never met this: its targets
choose among a few incident factors, and its bus-honest breath already kept relative magnitudes (RMS per node).

**I1.** The replaced state is anchor x U_b(rms(msg)), RMS-normalized per node (rms), so relative magnitudes per plane are kept.
State is still replaced each breath, with nothing accumulated. The anchors and the waist codes stay unit-modulus.

**Checks (train data only):**
- One-batch overfit at LR 1e-2: 5.66 -> 3.52 in 200 steps (unit modulus: 4.58). Round-2 CE at breath 6: 3.12.
- Full-data train-only run (PF_NOEVAL, 2000 steps), EMA train loss: 5.39 / 5.04 / 4.65 / 4.43 at steps 500 / 1000 / 1500 / 2000,
  still falling (unit modulus plateaued at 5.31).
- FW-5 / 7 / 8 / 9 / 10 re-PASS.

## 15. VERDICT (12-15): Prism Form 1 FAILS all four bars; decided by F1 seed 0
Run: F1, seed 0, Amendments A-I. The step count came from the B2/H3 plateau rule: it armed after the 5% fall and fired at step
6000 (EMA improvement 0.93% over 1000 steps). Bars are read on the EMA weights over the 649 test problems (585 for F1-ANS).
Artifact: docs/artifacts/prism_f1_F1_s0.json.

| bar | F1 s0 | bar line | NB-LOCAL | verdict |
|---|---|---|---|---|
| F1-ANS | 0.0188 | >= 0.0986, both seeds | 0.0786 | **FAIL** |
| F1-ROLE (round 1 at breath 6) | 0.2519 | >= 0.4774, both seeds | 0.4374 | **FAIL** |
| F1-WIRE (pair AUC) | 0.4941 | >= 0.70, both seeds | 0.6323 | **FAIL** |
| F1-ROUTE | F1 - PLACEBO <= 0.0188 | >= 0.020, both seeds | - | **FAIL** (arithmetic: F1 itself is below 0.020) |

**Why the other five runs were not launched.** Every bar requires both seeds. Seed 0 misses each bar line, so no seed-1 or
placebo / NOS result can change any verdict. F1-LOOP (F1 vs NOS) is descriptive only and was not bought with about 3 GPU-hours on a
reader below the majority class.

**Descriptive (seed 0):**
- Per breath, round 1: 0.178 / 0.220 / 0.243 / 0.229 / 0.263 / 0.252. Round 2: 0.100 / 0.136 / 0.158 / 0.121 / 0.178 / 0.164.
- Test majority-class baseline (train majority): round 1 0.368, round 2 0.280. **F1 reads below a constant guess.**
- Pair AUC per breath: 0.636 / 0.544 / 0.523 / 0.508 / 0.506 / 0.494. At breath 1 the pair state is still its anchor, whose
  structure field carries graph proximity, and it scores about the distance-only floor (0.633). **Every later breath destroys
  that signal.**
- F1-CLOCK0 (frames fixed to slot 0 at eval): round 1 at breath 6 falls 0.252 -> 0.155, round 2 0.164 -> 0.097. The reader leans on
  the rotating frame; the clock is load-bearing in what it learned.
- Raw weights vs EMA: round 1 0.225, ANS 0.019 (EMA slightly better).
- Train: EMA loss 3.57 at the plateau, above the 3.42 a model scores from the label frequencies alone. **The form did not fit even
  the label priors on train.**

**Reading (scoped to this form, regime: GSM8K rel-DSL rung 1, oracle numerals, <= 4-given Juliet, 6000 steps):**
- Form 1 as built does not read. It underfits train (above the prior loss) and scores below the majority class on test.
- Its breaths erase structure the anchors carried: pair AUC falls from 0.636 to 0.494.
- This closes the FORM, not the line (the patience charter). Neither the hexagon nor the waist nor Juliet's loop was tested, because
  the reader under them never reached the level of NB's bag of words.

**The next form (named, not pinned):** build up from the smallest canonical reader that beats the majority class. "Form 0": one
breath, a mention's bundle of word phases bound with their offset stamps, one unitary, readout against the frozen codes. Bar: >=
NB-LOCAL's round 1 (0.437). Then add one organ at a time, each paying its headroom: the M family, the S family / Juliet, the waist,
the hexagon. The first question is whether the canonical readout (frozen codes, one unitary) can carry what a bag of words carries.

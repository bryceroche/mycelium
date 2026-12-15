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

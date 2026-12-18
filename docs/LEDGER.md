# THE LEDGER (from the pure-BT reset, 2026-12-12)

Every registration, bar, verdict and ruling, chronological. If it isn't here it didn't happen. The full ledger before the reset
(`docs/phase1_skeleton_spec.md`, ~45k lines, 2026-05..12) lives at tag `pre-bt-cleanup-2026-12-12` and on branches `wave-v3` /
`binding-comprehension` (each branch carries its own tail). Numbers below quote committed artifacts; re-verify before reuse.

### 2026-12-12 13:08 -- THE RESET: the repo cut to the pure-BT line (Bryce: "clean up the repo in BIG way")
- Canonical architecture: `docs/BREATHING_TRANSFORMER_CANONICAL.md` (Bryce, 12-12). North star: `docs/CORE_THEORIES.md` (11-04).
- **THE PURE BT RULING** (12-12, recorded in the old ledger and here): no dot product, no RoPE, no residual stream, no MLP, no dense
  weight matrices, no global answer loss, no continuous drift. Attention -> conjugate unbind (Bryce's choice); covers the BT, not the
  reader. The operational definition of "no dot product" is in `CLAUDE.md` §1.
- **Carried forward (the evidence this direction stands on, all banked 12-12 unless dated):**
  - Wave V2.3 (Neon, Runs 1–18T, branch `wave-v2` -> old main): two-level Concept × Transformation phase-bound trees + the
    PrimeClockTree reached 97.84% / 97.30% ID (twinned) vs a parameter-matched transformer at 58.72%, with 3×3 OOD 99.6% vs 0.0%.
  - **Silhouette** (`docs/V3_SILHOUETTE_PREREG.md` §8.1): the decoder-side form CLOSES (B1 FAIL ratio 1.46, CI crosses 0; B2 FAIL
    +1.5 pts; B3 PASS; B4 PASS +3.9 vs placebo). The step type as a label is a weak shared cause.
  - **Spark 1** (§8.2): tied inverse phases EQUIVALENT (T-B1 PASS), no inverse-op gain (T-B2 FAIL, −3.4 pts). The per-type phases
    never left their random init (moved ~0.09 rad): fixed random codes serve the road.
  - **Shtuka breath** (rel-DSL tinygrad, branch `binding-comprehension` ledger): committed picks are already locked (0.05% / 0.01%
    revise); freezing committed rows HURTS (−0.025 both seeds, deep tail): committed rows are MESSENGERS. The real/imaginary split
    (real half carried, imaginary half free) is EQUIVALENT to control (−0.016) and does not clearly beat the full freeze (+0.010, seeds
    split). An inference-time mechanism read predicted far more recovery than training gave.
  - **Clocks + lens census** (`docs/V3_CLOCKS_LENS_PREREG.md` §5): of wrong operand picks (op right), SOURCE 0.56–0.57, ADDRESS 0.27,
    SWAP 0.14, FOCUS (wrong clause) 0.013. The text lens has no headroom; ~3/4 of errors are DATAFLOW (which result feeds which step).
    The S3-A geometric clock was at parity with control.
- **Open at the reset:** S3-PBT (first pure form: prime-stamped T256 buses, notebook messages, conjugate unbind, replaced state) +
  placebo S3-PBT0, bars PB-1..3 (`docs/V3_PURE_BT_PREREG.md`), running. **Canonical-compliance note:** S3-PBT uses dense complex
  linear maps and a dense 2048 -> 256 content projection, so under the canonical doc (no dense weight matrices) it is a DIAGNOSTIC
  CONTROL for message passing on the bus, not a canonical form. Its verdict is read as pinned; the canonical form replaces the dense maps
  with reflections / unitary permutations.

### 2026-12-12 13:22 -- S3-PBT VERDICT: PB-1/2/3 FAIL (form closes: underfit, number-only buses); THE CANONICAL FORM PINNED (Bryce: "word given for the canonical form with reflections!")
- S3-PBT step_all 0.032 / 0.031 vs S3-Ctrl 0.192 / 0.201; train loss 4.3 vs 2.9 (underfit); the placebo without messages slightly ahead
  (−0.025). Diagnosis: the buses carried only number tokens; the question's words never reached the step state. `docs/V3_PURE_BT_PREREG.md` §7.
- Pinned before any run: S3-PBTR (reflections + diagonal phases, no dense matrix, 59,651 params, + the sentence CONTEXT BUS) and its dense
  twin S3-PBTD; bars CR-1 (starvation), CR-2 (reflections' cost), CR-3 (parity). `docs/V3_CANONICAL_BT_PREREG.md`.

### 2026-12-12 14:17 -- CANONICAL FORM VERDICT: CR-1 FAIL, CR-2 EQUIVALENT (floor), CR-3 FAIL
- S3-PBTR (reflections, 59.7k params) TEST step_all 0.015 / 0.015, train loss 7.7–7.9; dense twin S3-PBTD 0.033 (loss 4.25) = S3-PBT
  (0.032): the sentence context bus changed nothing, so the starvation diagnosis was wrong. CR-2's EQUIVALENT is a floor effect.
  The pure skeleton has its own ceiling; suspects: bus crosstalk, the replaced state, magnitude discarded. `docs/V3_CANONICAL_BT_PREREG.md` §5.

### 2026-12-12 14:17 -- AUTOPSY PINNED (zero-GPU): is bus CROSSTALK the pure skeleton's ceiling?
- Read: banked S3-PBTD 2026 + S3-PBT 2026 checkpoints, TEST, teacher-forced. Pointer hit rate (pick in the gold valid set, active steps)
  with the BUS read (as trained) vs a CLEAN read (same weights, each candidate scored directly against the query: Re<c_n, q>/P, the
  bus's coherent term without cross terms; the breath's content read likewise direct). Also the bus logits' noise share
  (1 − corr(bus, clean)^2).
- Caveat stated before reading: the weights were trained WITH crosstalk, and an inference-time mechanism read can overstate (shtuka-RI).
- PREDICTION: CROSSTALK BINDS iff clean − bus >= +0.05 pointer hit rate on both checkpoints. I predict YES (55%).
- **AUTOPSY RESULT (14:19; `docs/artifacts/wave_v3_pure_bt_crosstalk.json`): CROSSTALK_BINDS = NO, the opposite way.** Teacher-forced TEST
  pointer hits: bus 0.377 / 0.382 vs clean 0.056 / 0.032 (S3-PBTD / S3-PBT); the bus logits are 99% uncorrelated with the coherent
  content term (noise share 0.990 / 0.995). Prediction YES: miss. **READ:** the trained engine does not select by CONTENT match; it lives on
  the cross terms (periodic prime stamps x other packets = a structured, address-pattern signal). Caveat (pinned): the clean read also
  moves the breath state off its trained path, so part of the collapse is distortion. The raw-text fence (old refuted-cell map: "the
  engine consumes parser output, never raw text") predicted this family of failure: the pure engine was asked to READ.

### 2026-12-12 14:52 -- THE BOOKEND RULING (Bryce) + THE CANONICAL WAVE ENGINE ON THE REL-DSL PINNED
- Ruling (canonical doc §12): no MLP end to end; no conventional reader; the engine reads typed structure only, never raw tokens; the
  Rainbow Prism is the front bookend over structure; the task ladder starts structure-native (rel-DSL), GSM8K waits for a canonical
  front bookend.
- `mycelium/rel_dsl.py` (slim, witnessed identical to the banked harness) + `scripts/run_rel_dsl_pure.py` (message passing along the
  factor graph by phase binding, Householder unitaries, replaced state, notebook + prime stamps, the graph-Fourier prism in decade
  bands, 18,177 params). Arms PURE s0/s1, NOPRISM s0, PLACEBO s0; bars RP-1..4 vs the trivial floor (DEEP 0.855) and the banked
  NOTEBOOK BT (0.9534 / 0.9858). `docs/V3_REL_DSL_PURE_PREREG.md`.

### 2026-12-13 07:54 -- REL-DSL PURE ENGINE VERDICT: RP-1/2/3 FAIL, RP-4 EQUIVALENT
DEEP 0.013 (both seeds) vs trivial 0.855; TRAIN 0.34 on 47 structures. Autopsy: result-role pick 0.56 at ~1.8 candidates (chance); breaths add nothing. Representability gap (no route for a content-independent role preference: the anchor binding scrambles it). A FAIL closes this form, not the line. docs/V3_REL_DSL_PURE_PREREG.md §7.

### 2026-12-13 09:19 -- REL-DSL FORM 2 (ROLE route) VERDICT: RR-1/2/3 FAIL as pinned
DEEP 0.013 -> 0.451 / 0.432; TRAIN 0.68 / 0.70; per-var 0.95; trivial 0.855 still ahead. RR-1 pick clause was mis-pinned (perfect model picks the result factor 0.758; seeds 0.768); fails on TRAIN anyway. Breaths still add nothing: known-ness has no route to the score (form 1 disease, second organ). Next: a readiness route. docs/V3_REL_DSL_ROLE_PREREG.md §4.

### 2026-12-13 11:24 -- REL-DSL FORM 3 (READY route + no-waves control) VERDICT: RD-1/2/3 FAIL, RD-4 HURT
READY DEEP 0.473 / 0.449, TRAIN 0.64 / 0.72; READYNW (pointer score zeroed) = the trivial result plan EXACTLY on every split and depth
(TRAIN 0.936, DEEP 0.855). Waves on = -0.383 DEEP and -0.30 TRAIN: the learned content score is active noise, and per-var accuracy falls
across breaths (0.99 -> 0.94). Readiness adds nothing beyond the result plan (the executor already fires in readiness order). Next:
zero-GPU autopsy of the content score (scale census, non-result gold ranking per breath, bounce-back). docs/V3_REL_DSL_READY_PREREG.md §4.

### 2026-12-13 -- BUS AUTOPSY (zero-GPU): the T256 bus read is dead from breath 0 (Bryce's gut CONFIRMED)
Unbind fidelity |<read, t_v>|/P on READY s0/s1: honest bundle 1.00, after per-plane unit() 0.60, as built (Householder U_f between bind and
conjugate unbind) 0.053-0.057 = the random floor (0.055), flat over all 10 breaths: not crosstalk pile-up; the unbind never worked.
Content signal on hard vars is a mid-loop transient (peak 0.96 at b3 vs chance 0.81, back to chance by b9). Next form: unbind before
any unitary, keep magnitude, snap vs a frozen codebook. docs/V3_REL_DSL_READY_PREREG.md §5.

### 2026-12-13 -- REL-DSL FORM 4 (THE BUS-HONEST BREATH) PINNED before any run (Bryce's word)
One change vs READY: bundle with magnitude kept, exclude self, conjugate unbind directly after the bundle (no unitary between), bind the
factor anchor, RMS-normalize, then U_v; U_f removed. Snap deferred (no honest frozen codebook for var packets). Witnesses pass on CPU.
Arms BUS s0/s1 vs banked READYNW s0; bars RB-1..5. docs/V3_REL_DSL_BUS_PREREG.md.

### 2026-12-13 13:31 -- REL-DSL FORM 4 (BUS) VERDICT: RB-1 HURT, RB-2..5 FAIL; AUTOPSY: the readout, and the rung is a clean CSP
BUS = READY to the third decimal (DEEP 0.429 / 0.471). Zero-GPU: every arm incl. no-waves executes TRAIN 1.000 at breath 1 and DECAYS
(circular readiness re-scores solved vars into cycles; the pinned readout reads breath 9). Commit-at-fire readout = 1.000 on every split
for all trained arms INCLUDING no-waves (untrained 0.361 / random 0.434 DEEP): with the solver's readiness certificate the rel-DSL is
forward chaining; the waves are unneeded and hurt at every breath. The rung cannot test the waves as posed. docs/V3_REL_DSL_BUS_PREREG.md §5-6.

### 2026-12-13 -- REL-DSL FORM 5 (THE WAVES CARRY READINESS) PINNED before any run (Bryce's word)
Bus-honest breath + commit-at-fire in the forward; the readiness term removed (the executor certifies commits, never names what will be
ready). Arms WAVE s0/s1 + control WAVENW s0; bars RW-0..4 (RW-1: DEEP >= WAVENW + 0.020 both seeds). docs/V3_REL_DSL_WAVE_PREREG.md.

### 2026-12-13 15:10 -- REL-DSL FORM 5 (WAVE) VERDICT: RW-0 PASS, RW-1..4 FAIL
WAVE DEEP 0.830 / 0.832 vs control 0.855 (= trivial); TRAIN 0.936 = control (first form whose waves do not wreck the fit). Unbarred, both
seeds: SHALLOW +0.021 / +0.026 over the control, DEEP -0.025 / -0.023, loss growing with depth (d8 -0.14): the waves learn something at
training depth that does not extend. docs/V3_REL_DSL_WAVE_PREREG.md §5.

### 2026-12-13 -- FORM 5 GAIN AUTOPSY (zero-GPU): the waves read GIVEN-ness one hop, not DERIVED known-ness
The 11 shallow gains (same items both seeds) are all factors ready at breath 0 from givens, held from breath 0 (9/11), 6/11 backward solves.
Deep losses: picks drift late onto never-ready factors. Neither propagation nor trial-and-error. Hypothesis: the prime stamp rotates the
notebook's known code under a fixed reader. docs/V3_REL_DSL_WAVE_PREREG.md §6.

### 2026-12-13 -- FOCUS CHECK (zero-GPU): the stamp wheel is not the blur; derived known-ness is barely learned, not out of focus
WAVE s0/s1 at inference: HOLD0 (all stamps = the givens' stamp) DEEP 0.830/0.821 vs as-trained 0.830/0.832; HOLD5 does not erase the shallow
gains; notebook removed -0.025 DEEP; writing fired vars back as givens in the anchors: null (untrained). Depth <= 2 training is solvable from
givens in one hop: no pressure to read derived facts. docs/V3_REL_DSL_WAVE_PREREG.md §7.

### 2026-12-13 -- REL-DSL FORM 6 (WRITE-BACK TRAINED) PINNED before any run (Bryce's word)
WAVE + the executor writes each fired var back in the givens' format (anchor flag = known, every breath), trained from scratch. Arms WB s0/s1
vs banked WAVE / WAVENW; bars RWB-1..4 (RWB-1: DEEP >= 0.875 both seeds). docs/V3_REL_DSL_WB_PREREG.md.

### 2026-12-13 17:06 -- REL-DSL FORM 6 (WB) VERDICT: RWB-1..4 FAIL; AUTOPSY: the anchor was bound, not conjugate-unbound
WB DEEP 0.823 / 0.826 = WAVE. TRAIN frozen at 0.936 (items 11/19/20) across WAVE/WAVENW/WB; item 19 is a one-hop given solve no arm fits.
Cause: bus_breath binds msgs WITH the factor anchor (m_f * a_f), so the per-item random symbols never cancel. Probe: given-count decodable R^2
0.356 as built vs 0.798 with conj(a_f) (DEEP), 0.284 vs 0.802 (MID). A representability bug of mine since form 4. docs/V3_REL_DSL_WB_PREREG.md §5-6.

### 2026-12-13 -- REL-DSL FORM 7 (THE CONJUGATE ANCHOR) PINNED before any run (Bryce's word)
WB with a_f -> conj(a_f) in bus_breath (message, self term, self-exclusion). Arms CONJ s0/s1; bars RC-1..4 (RC-1: TRAIN >= 0.957 both seeds =
the frozen items open; RC-2: DEEP >= 0.875). docs/V3_REL_DSL_CONJ_PREREG.md.

### 2026-12-13 18:50 -- REL-DSL FORM 7 (CONJ) VERDICT: RC-1/2/3 PASS, RC-4 FAIL -- the first wave form past the trivial plan
CONJ DEEP 0.885 / 0.880 vs trivial 0.855 (+0.030 / +0.025), vs WB +0.06; TRAIN 1.000 (the frozen items open); MID 0.925 / 0.922. Parity not met
(0.883 vs 0.9496); the gain thins at d8. Entropy read: stuck deep vars start confident on a never-ready factor and HEAT (fixed population
0.10 -> 0.18), so the next lever is crosstalk (symbol-free edges), not cooling. docs/V3_REL_DSL_CONJ_PREREG.md §5-6.

### 2026-12-13 -- REL-DSL FORM 8 (SYMBOL-FREE EDGES) PINNED before any run (Bryce's word; "one step, not two")
CONJ with no per-item symbol phase (identity = incidence + prism position; 8,449 params). Pre-flight: relabel-invariant exactly (0.0 vs CONJ
3.61); given-count R^2 0.976 vs 0.761. Arms EDGE s0/s1; bars RE-1..4 (RE-3: DEEP >= CONJ + 0.020). docs/V3_REL_DSL_EDGE_PREREG.md.

### 2026-12-13 20:13 -- REL-DSL FORM 8 (EDGE) VERDICT: RE-1/2 PASS, RE-3/4 FAIL -- the symbol carried nothing; the stuck vars are not crosstalk
EDGE DEEP 0.889 / 0.878 = CONJ (+0.004 / -0.002) at half the params, exactly relabel-invariant -> EDGE is the base forward. Entropy: the
never-committed deep vars are unchanged (466 / 482 vs 492 / 486) and still heat (0.11 -> 0.28): form 7's crosstalk diagnosis REFUTED. The
deep unknown share stalls at ~0.05 from breath 7. Next: zero-GPU autopsy of the stuck vars. docs/V3_REL_DSL_EDGE_PREREG.md §5.

### 2026-12-13 -- REL-DSL FORM 8 STUCK-VAR AUTOPSY (zero-GPU): the deep gap is DEADLOCK, never a wrong commit
EDGE: 0 wrong commits; every failed deep item holds a never-fired var; ~60% of stuck vars sit in a wait-for cycle and ~60% point at a
factor in their gold set (each pick "right" per var, jointly cyclic). Root misses ignore a gold factor ready since breath 1-3. Candidate
root cause: the target is "a gold factor", the fire rule needs "a READY gold factor". docs/V3_REL_DSL_EDGE_PREREG.md §6.

### 2026-12-13 -- CORRECTION + FIXTURE AUDIT (zero-GPU): form 8 §6 struck; the rel-DSL items leak the plan through factor order
Every derived var has ONE gold factor, so §6's target-mismatch read was wrong; the RTGT form built on it was withdrawn before any run (TRAIN
loss 0 under both targets). The deep stalls are INV+alt vars (inverse solve, but some factor's result) stuck 55-66%, held there by the learned
role constant rb (equalized at inference: DEEP 0.9332 x2, order-clean). FIXTURE: factors are listed in solution order ("first incident
factor" = DEEP 0.999); the equivariant engine sees order only via exact argmax ties. Shuffled re-score: EDGE/CONJ/WAVE/BUS/READY identical
(banked verdicts clean); the WAVENW "trivial" reference was leak-inflated (0.855 -> 0.417; order-free trivial 0.446). FLAGGED: TGNOTEBOOK
parity comparator + the ALTERNATION RULING's rel-DSL evidence are unaudited for ties. docs/V3_REL_DSL_EDGE_PREREG.md §7.

### 2026-12-13 -- REL-DSL FORM 9 (NO ROLE PRIOR) PINNED before any run (Bryce's word; "map shuffle reduce")
EDGE with the per-role code score removed (7,681 params; witness: EDGE weights through this forward = 0.9332 x2). Bars: GUARD (shuffled
re-score within 0.005, else VOID), RN-1 TRAIN >= 0.98, RN-2 DEEP >= EDGE + 0.020, RN-3 INV+alt stuck <= 0.25, RN-4 parity (flagged).
docs/V3_REL_DSL_NOBIAS_PREREG.md.

### 2026-12-13 21:48 -- REL-DSL FORM 9 (NOBIAS) VERDICT: GUARD + RN-1/2/3 PASS, RN-4 FAIL; unbarred: 16 breaths at inference -> DEEP 0.990 / 0.993
DEEP 0.933 / 0.918 (+0.044 / +0.040 over EDGE), order-clean; INV+alt stuck 0.05 / 0.10 (EDGE 0.55 / 0.66); 0 wrong commits. Gain at d5-6; d7+
lose at NB 10. The unknown share still falls at the last breath, so the tail is breath-limited: the same weights at NB 12 / 14 / 16 score
0.964-0.970 / 0.974-0.981 / 0.990-0.993 (TRAIN 1.000, shuffled identical). UNBARRED (post hoc; comparator not run at NB 16, unaudited).
docs/V3_REL_DSL_NOBIAS_PREREG.md §5-6.

### 2026-12-14 -- COMPARATOR AUDITED + THE 16-BREATH READOUT PINNED before seeds 2 / 3 exist (Bryce's word, option 1)
TGNOTEBOOK (old harness @ c8919a37) replays exactly and is order-clean; at equal budgets it plateaus: NB 10 / 12 / 14 / 16 mean 0.9696 /
0.9747 / 0.9727 / 0.9686 (NOBIAS s0/s1, unbarred: 0.926 / 0.967 / 0.977 / 0.991). Parity bars of forms 7-9 stand; the alternation ruling's
rel-DSL flag is resolved for this arm. Fresh draw = new training seeds (NOBIAS is deterministic in the items; no further deep data):
NOBIAS s2/s3, read at NB 16. Bars GUARD, R16-1..5 (R16-4 parity at equal budget >= 0.9486; R16-5 >= 0.9886). docs/V3_REL_DSL_NB16_PREREG.md.

### 2026-12-14 07:14 -- REL-DSL 16-BREATH READOUT VERDICT (NOBIAS s2/s3): GUARD + R16-1..5 ALL PASS
Fresh seeds of the unchanged form, read at the pinned NB 16: DEEP 0.9919 / 0.9909 (NB 10: 0.9656 / 0.9443; gain +0.026 / +0.047), TRAIN
1.000, shuffled identical. Mean 0.9914 vs TGNOTEBOOK@16 0.9686 (+0.023; R16-5 margin +0.003, thin): on this rung, at 16 breaths, the
7,681-param pure BT passes the 742,976-param attention-notebook comparator. NB-10 seed spread 0.918-0.966 collapses to 0.990-0.993 at NB 16.
Residue: 8-9 items per seed at d7-d8. Not claimed: past 16, or training at 16. docs/V3_REL_DSL_NB16_PREREG.md §5.

### 2026-12-14 17:28 -- REL-DSL 20/24-BREATH READ (zero-GPU, pinned 6d446b9e): GUARD + RX-1 (no drift) + RX-2 (tail closes) ALL PASS
NOBIAS s0-s3 (trained at NB 10): DEEP@24 0.999 / 1.000 / 1.000 / 1.000 (mean 0.9998; one d6 item left on s0), TRAIN/SHALLOW 1.000,
monotone 16 -> 20 -> 24 on every seed, shuffled identical. Comparator unbarred: TGNOTEBOOK mean 0.9686 -> 0.9539 -> 0.9241 (degrades past
16). The NB-16 "flat" fixed point resolved by 24: flat-over-4-breaths is not a deadlock proof. rel-DSL row closed. docs/V3_REL_DSL_NB24_PREREG.md §4.

### 2026-12-14 -- KEY-SCHEME BUS READ (zero-GPU, pinned 6ce14b9f): VOID (witness mis-specified: random row's exploratory draw unreproducible)
Descriptive only. Pairwise crosstalk at 64 keys: golden family (plane j steps by frac(j phi)) 0.087 / 0.015 max / rms vs random ~0.17 /
0.06 vs prime stamps 0.334 / 0.178. Under bind -> bundle -> unbind -> cleanup the golden advantage vanishes (recall within +0.005 of random
at every K; capacity95 = 24 for all); prime runs slightly below random (-0.036 at K 64). Bus capacity is K / P, not key spacing; golden
keys are free, never worse, not a lever. NOBIAS golden-stamp retrain HELD. docs/V3_KEY_SCHEMES_PREREG.md.

### 2026-12-14 21:39 -- REDUNDANCY + FIXED-POINT READ (zero-GPU, pinned 654bff62): WA/WB PASS; RA-1/2/3 FAIL, RA-4 PASS; RB-2 INSUFFICIENT
Corruption on gold rel-DSL graphs (DEEP; MID agrees). The silent share of harmful corruptions: OP swap 1.000 baseline -> 0.573 with one
checksum -> 0.377 with units. REWIRE: 0.462 -> 0.278 -> 0.325. DROP is never silent. One redundancy channel leaves about 1/3 silent, so
Step 1 needs two or more stacked channels. Conflict cores are local (0.459 of rel factors). Fixed point: the NOBIAS S16/S24 schedules
extended to 40 breaths solve every item on every seed and split by breath 33. There is no permanent stall, so RB-2 has no STUCK class.
The s3 item resolves by more breaths (b23). Plateau deltas show no 2-cycle (alternation 0.24 vs chance 0.25).
docs/V3_REL_DSL_REDUNDANCY_PREREG.md Verdict.

### 2026-12-14 22:15 -- WEAVE PROBES (zero-GPU, pinned a327e04b): PW/RW PASS; PA-1 FAIL (rb HURTS); RT-2 FAIL (diagnosis not sharp)
Red-black state schedule at inference on sync-trained models: EDGE NB 20 DEEP 0.922 / 0.894 vs sync 0.961 / 0.916, i.e. -0.038 /
-0.022, and stuck vars rise. NOBIAS loses 0.01-0.06. At equal updates per var it roughly breaks even. Scope: inference only, not an
rb-trained BT. Retraction with justifications is exact (0 / 8080 misses): it keeps ~0.70 of derived values and resumes to gold. But a
checksum conflict has ~3.7 consistent single-factor suspects, and only 0.143 DEEP conflicts are uniquely diagnosed. Localizing the
culprit needs more independent witnesses. docs/V3_REL_DSL_WEAVE_PREREG.md Verdict.

### 2026-12-15 -- STACKED-CHANNELS READ (zero-GPU, pinned 658fd3d8): SW PASS; SC-1 FAIL (OP 0.244 > 0.20); SC-2 FAIL (REWIRE); SC-3 PASS pooled 0.641
DEEP silent / harmful, CK+UNIT: REWIRE 0.200, OP 0.244. Two checksums (CK2): 0.207 / 0.379. All three (CK2+UNIT): 0.148 / 0.170.
The channels miss almost independently (observed / independence 1.02 / 1.13). Each channel multiplies silence by ~0.6-0.7, and about
1/6 stays silent with three. Units are the op-swap channel (unique diagnosis 1.0 when they fire); checksums are the rewire channel
(they smear: CK2 unique 0.289). REWIRE localization stays under 0.50 even stacked (0.454). Step 1 carries both kinds plus per-factor
confidence; view unanimity stays the main wall. docs/V3_REL_DSL_STACKED_PREREG.md Verdict.

### 2026-12-15 -- STEP-1 INTERFACE CONTRACT v1 PINNED (zero-GPU; mycelium/step1_contract.py + docs/STEP1_INTERFACE_CONTRACT.md)
The contract is a machine:
- validate / normalize (registry macro expansion + pct rewrite) / split (NOBIAS item vs certifier-only bundle: values, restatements,
  units, confidences).
- Witness: all 23,000 banked rel-DSL fixture rows validate, and split reproduces facs / der / ok exactly. Forward rows are refused
  (V2_PENDING).
Coverage of the 50,653-row banked mix: v1 23,377 (46.2%); with forward-only fdiv / mod / sel (v2, needs a NOBIAS form + GPU word)
28,170 (55.6%).
Found on the way:
- FRAC_OF is (a*x)//k (forward), not a/k*x.
- 6,556 mint-looking rows carry all-zero solution vectors that row_gold reads as gold 0. 5 entered the rel-DSL fixture (1 TRAIN, 1
  MID; banked verdicts stand). A row_gold fence is flagged, not yet built.
Redundancy channels are certifier-side: NOBIAS has only seen just-determined graphs.

### 2026-12-15 -- ZEROED-VECTOR FENCE BUILT (custody_gold.row_gold; Bryce's word)
A mint row with an all-zero placeholder solution vector now hard-errors: no key. Census effect: every one of the banked census's 1,029
NATIVE off_key rows was a placeholder (off_key -> 0), and FIXTURE goes 23,000 -> 22,995. The banked rel-DSL fixture file is unchanged
and its verdicts stand (1 TRAIN + 1 MID item affected). Contract coverage with the fence: v1 23,372 (46.1%), v2 28,165 (55.6%).

### 2026-12-15 -- STEP-1 FRONT END: the rulings decide the encoder question; rung-1 fixture located; one design flag raised
The relay proposed a frozen encoder first. The bookend ruling (canonical BT doc §12, 12-12) forbids a conventional reader in the
canonical machine "even as a front end", so the 8M student reader may run only as a MEASUREMENT CONTROL. Canonical path: an MLP-free
Rainbow Prism bookend.
Fixture census:
- Synthetic-English sets fit v1 poorly: bigtest 0 / 1,500 (paired systems, not forced); algebra2-4 0-6% (mostly v2 forward ops).
- Rung 1 = the 10,724 GSM8K rows (3,364 problems) inside the rel-DSL fixture: dataset keys, prose -> contract graph.
FLAGGED for Bryce: what the prism reads (§12 says typed structure, never raw tokens). Is a token as a typed symbol within the ruling?
docs/STEP1_INTERFACE_CONTRACT.md §7.

### 2026-12-15 -- WL TREE CENSUS (zero-GPU, descriptive; scripts/census_wl_trees.py): the gold graphs grow a ~6-level tree by pure math
Bryce: tree growth must be driven by pure math, not our ideas. Weisfeiler-Lehman refinement on 3,666 GSM8K gold structures; round 0 =
the contract's types only. Refinement is a tree by construction, deterministic, order-free and relabel-invariant.
Bits left to the leaf by round 0..6:
- Transformation side (12,983 factors): 11.0 / 8.2 / 3.2 / 1.3 / 0.31 / 0.10 / 0.02.
- Concept side (25,606 vars): 11.1 / 8.3 / 5.8 / 2.2 / 0.96 / 0.27 / 0.09.
The descent closes in about six rounds, matching six breaths, which we did not impose.
Recurrence (color seen in >= 5 distinct problems; tree_db's promote rule): T 1.00 / 1.00 / 0.82 / 0.57 / 0.38 / 0.34 / 0.32; C
1.00 / 1.00 / 0.97 / 0.69 / 0.55 / 0.42 / 0.38. The reusable part (atoms) is rounds 0-2 or 0-3; deeper colors are mostly
per-problem (slots, volatile composite keys), so the math draws the atom / slot boundary.

### 2026-12-15 -- TEXT -> WL COLOR PROBE (zero-GPU, pinned 706492ac): VOID (witness mis-specified: shuffled-label NB sits below majority)
Descriptive (test): round 1 MAJ 0.481 / MAG 0.490 / NB 0.539 / Welford centroid 0.116; round 2 0.289 / 0.289 / 0.315 / 0.049.
BIRCH NMI 0.12-0.29 (leaf-count inflated). Words beside a numeral carry about +0.05 of its round-1 role. That is the binding theorem
(C2) again: a WL color is relational, so the coarse descent cannot be read per mention. The reader's breaths must relate mentions to
each other. docs/V3_TEXT_WL_PREREG.md Verdict.

### 2026-12-15 -- TEXT -> WIRING PAIR PROBE (zero-GPU, pinned d2157f31): PW PASS; PX-1 FAIL (AUC 0.644 < 0.75); PX-2 FAIL (+0.011 over distance)
Given-pair "shares a gold factor" on 677 test GSM8K problems: distance + same sentence alone give AUC 0.633; the words between add
+0.011. Accuracy at 0.5 is below base (0.696 vs 0.720). Every pair is right in 18-19% of problems. With the WL probe, local lexical
statistics read neither a numeral's role nor its partner; the wiring lives in whole-problem structure, which is the breaths' job.
Measured floor: AUC 0.63. docs/V3_TEXT_PAIRS_PREREG.md Verdict.

### 2026-12-15 -- JULIET HEADROOM (zero-GPU, pinned d32ce781): JW PASS; JH-1 FAIL (median 257 candidates); JH-2 FAIL (Occam never unique)
Oracle givens + root atoms (+ - x /), every given used, at most one reuse, positive intermediates, positive-integer answer. Over 595
GSM8K test problems: median 257 candidate answers (110 / 620 quartiles), gold among them 0.911. Occam (fewest leaves) narrows to a
median 22 with gold inside 0.570, never alone. The breaths must supply about 8 bits per problem; Juliet's pruning is necessary, far
from sufficient. docs/V3_JULIET_HEADROOM_PREREG.md Verdict.

### 2026-12-15 -- PRISM FORM 1 PINNED (design pin, before any code; docs/V3_PRISM_FORM1_PREREG.md)
The relational reader on GSM8K.
- Romeo, the canonical phase-binding breaths over a typed token / mention / question / pair structure on the U-M-S hexagon, predicts
  LOCAL structure: per-given WL round-1 / round-2 colors (coarse-to-fine: breaths 1-3 at round 1 by subtree marginal, 4-6 at round
  2) and given-pair wiring.
- Juliet enumerates exact candidate answers (root atoms) and writes certificates back in the S corners.
- The answer = the candidate Romeo's local evidence supports most. No answer loss; a codebook waist snaps to round-2 atoms after
  breath 3.
- Arms: F1, F1-PLACEBO, F1-NOS, NB-LOCAL (CPU), CTRL (8M student probe, descriptive, never built forward).
- Bars: F1-ANS (>= NB-LOCAL + 0.020 both seeds, 45%), F1-WIRE (AUC >= 0.70, 50%), F1-ROLE (>= 0.58, 45%), F1-ROUTE (placebo, 55%).
CPU witnesses FW-1..6 gate the launch. Flag kept open: §12 token-as-typed-symbol.


## 2026-12-15 — Prism Form 1, Amendment A (before any code): the cube + the tight core
Bryce's gut calls: the Rubik's cube (opposite face pairs) and the swimmer's tight core.
- The hexagon order is the cube {0,1}^3 seen down its body diagonal (checked numerically). A 60-degree step is the S6
  rotoreflection, alternating single and paired corners. Opposite breaths are complements. The first half (U, UM, M) is
  Romeo-only; every second-half corner touches S.
- Audit find: the pinned waist snapped mentions only, but pair states written in breaths 2-3 are read at breath 4, so the
  waist had a bypass. Fix: pairs snap to the frozen wiring code (radius reset); token states are static. The sever read
  covers both lanes.
- New witness FW-7: noise inside the snap cells leaves breaths 4-6 bit-identical. No bar moved.

## 2026-12-15 — Prism Form 1, Amendment B (before any code) + fixture build: FW-2 PASS, FW-4 PASS
- EMA (Bryce's thermal-ballast gut). The bars read a weight EMA (decay 0.999). The step count comes from a pinned EMA plateau
  rule on seed-0 train loss. No EMA inside the forward: a running state average is a gated residual, and PURE BT forbids it.
- Forward normal form: 2,325 / 3,226 gold graphs solve a factor for an arg (a/b written as mul(x, b) = a). Targets are now WL
  on the FNF graph, which changes 37.5% of the givens' round-2 colors. F1-ROLE is re-anchored to NB-on-FNF + 0.040 (same
  margin), written before that number exists.
- Fixture: 3,164 problems (2,515 / 649). FNF values exact 3,164 / 3,164. WL relabel-invariant. Splits disjoint by pkey and text.

## 2026-12-15 — Prism Form 1: labelled Juliet built; FW-1 PASS, FW-3a/b/c PASS (Amendments B6, B7; before any model code)
- B6 (div gets num/den roles; candidates enumerated as label states) and B7 (labelled Juliet on <= 4 givens) are in the prereg.
- B7 costs 1 test problem: the value CAP already truncates 63 / 64 five-given test problems. The F1-ANS denominator is 585, with
  gold-in-A 0.9111.
- FW-1: values equal the banked enumerator on every problem; gold-in 0.9113 / 586 (banked 0.9109 / 595).
- FW-3a 0 / 2,486 misses, FW-3b 0 / 1,939, FW-3c 0 / 1,989 (DP vs brute force).
- Witness at work: the first FW-3b run missed 743. The DP dropped one child's records when both children were internal; values
  were unaffected and labels were wrong. Fixed and rerun from scratch.

## 2026-12-15 — Prism Form 1, Amendment C (before any reader code): connecting to the clocks
Bryce's gut: "a problem connecting to the clocks". Checked against NOBIAS's code. Three disconnects, all fixed in the pin.
- C1: there was no log-10 prism. The anchors are now band-limited on the reader graph with NOBIAS's own BANDS and n_bands_seen
  (NB = 6: 1, 1, 2, 2, 3, 3 bands).
- C2: offset stamps and breath stamps shared prime slots (exact alias). Now one table with disjoint slots (cross |cos| <= 0.329 at
  P = 256), and the S-corner certificates carry their breath stamp.
- C3/C4: no breath-indexed parameters; the clocks are structure-only, so they cross the waist (FW-7 extended to anchors and stamps).
- Flag: one clock with disjoint slots vs disjoint planes per rotor; Bryce's call.

## 2026-12-15 — Prism Form 1, Amendment D (before reader code): 12-digit register on the log-10 clock
Bryce's gut: "12 digits". The pin gave the reader only a number's decade, about 2 bits, because every fixture given is an integer
below 10^4. So 12 / 60 / 24 / 7 (role cues) were indistinguishable.
- The mention anchor is now a 12-slot digit register (10^-4 .. 10^7): frozen digit codes bound to frozen decade codes.
- NB-LOCAL gains the exact numeral as a feature, so the comparison stays fair.
- Other readings of 12 recorded: the hours of the hexagon; the cube's 12 edges, so the anchor tier touches breaths 2 / 4 / 6.

## 2026-12-15 — Prism Form 1, Amendment E (flags closed; bridge-rule certificates) + F (route by kind; Bryce's "misrouting from the clocks")
- E: Bryce delegated the flags ("I trust your judgment"). §12 word phases and the one-clock layout are closed.
- E: certificates were hard writes from soft top-K scores, which breaks the bridge rule. They now use the notebook commit form:
  Romeo commits one pair per S corner, and Juliet writes the exact consequences (KNOWN / DEAD; UNSAT flips the commit).
- F: measured misroute. On the reader graph the red band is one eigenvector, so with the whole anchor band-limited, breaths 1-2
  saw tokens 0.919 alike and a node kept 0.136 of its own content. The reading corner was blind.
- F fix: the prism carries structure only (kind flags). Content (words, digits, certificates) and the prime stamps bind locally.
  FW-8 added.

## 2026-12-15 — Prism Form 1: reader built, FW-5/7/8/9/10 PASS, NB-LOCAL bars set; Amendment H (timing belt, LR, plateau arming)
- NB-LOCAL: ANS 0.0786 / 585 -> F1-ANS bar 0.0986. The round-1 FNF anchor is 0.4374 -> F1-ROLE bar 0.4774. Pair AUC 0.632.
- First F1 s0 launch stopped at step ~1000, before any test read. At LR 3e-4 the loss was flat (5.64 -> 5.62), and the B2 rule
  would have fixed the step count at an untrained 1500.
- Train-only diagnostic: LR 1e-2 learns (one-batch overfit 5.69 -> 4.58 / 200 steps). The S-only corner (b5) forgets what was read
  (descriptive).
- Perf: fused reflections recomputed inner products (0.9 s/step). Materialized + code pullback gives 0.31 s/step. FW-10 confirms
  this is exact.
- H1 timing belt (Bryce): prism bands 1,2,2|3,3,3, so violet opens on the waist / round-2 / Juliet tooth (breath 4).
- H2 LR 1e-2. H3: the plateau rule arms after a 5% fall. Barcode gut: recorded, maps onto parts already built.

## 2026-12-15 — Prism Form 1, Amendment I (before any test read): the replaced state keeps its radius
- The relaunch under H plateaued at train loss 5.31, above the label-prior loss of 3.42. Stopped at about step 3000; no test read.
- Cause: per-plane unit() on the updated state erased the radius (= confidence), so broad posteriors over 283 frozen codes were
  unreachable.
- Fix: RMS per node (relative magnitudes kept, as NOBIAS's bus-honest breath). Overfit: 3.52 vs 4.58. Full data: 4.43 at step 2000
  and falling. Witnesses re-PASS.

## 2026-12-15 — VERDICT: Prism Form 1 FAILS all four bars (decided by F1 seed 0)
- F1 s0 at 6000 steps (the plateau rule): ANS 0.0188 (bar 0.0986, NB 0.0786); round 1 0.252 (bar 0.477, NB 0.437); pair AUC 0.494
  (bar 0.70, NB 0.632). ROUTE FAILS by arithmetic. The other five runs were not launched: no result could change a verdict.
- Below the majority class (round 1 0.368 / round 2 0.280); train loss 3.57 is above the prior loss of 3.42 (underfit). Pair AUC
  falls from 0.636 at breath 1 (the anchor's structure, about the distance floor) to 0.494 at breath 6: the breaths destroy the
  signal.
- CLOCK0 sever: round 1 0.252 -> 0.155 (the clock is load-bearing).
- This closes the form, not the line. Next (named): Form 0, one breath of word-phase bundle + offset stamps + one unitary vs the
  frozen codes, bar >= NB's round 1 (0.437); then add organs one at a time, each paying its headroom.

## 2026-12-15 — Bryce's per-breath answer-digit gut (9e8 -> 9.3e8 -> 9.26e8): zero-GPU read (descriptive; scripts/audit_answer_digits.py)
- Headroom, over 533 test problems with gold among Juliet's candidates: all candidates median 273 (8.1 bits); the decade alone 63
  (6.0 bits); decade + 1 digit 9 (3.2 bits, unique 0.225); + 2 digits 1 (unique 0.765); + 3 digits unique 0.955. Gold lengths 1/2/3/4
  digits: 95/267/132/39, so on rung 1 "two significant digits" is usually the whole answer.
- Free lunch: none. The decade from question words + the givens' sizes: NB 0.501 vs majority 0.498. Decade + leading digit: NB 0.149
  vs majority 0.133.
- Reading: the digits are worth most of Juliet's ambiguity, but they are not on the surface. Predicting them means doing the
  arithmetic, which is Juliet's. Canon-consistent form (parked until after Form 0): coarse-to-fine selection over Juliet's candidate
  values grouped by digit prefix (the trie of the 12-digit register). Romeo's structural evidence is summed per bucket; breath k
  picks among depth-k buckets; soft only (the bridge rule).
- Flag: grading breath k on the gold's bucket is an answer-level loss, against the nursery ruling (no global answer loss). It is
  Bryce's to overrule; not built.

## 2026-12-15 — Prism Form 0 PINNED before any run (docs/V3_PRISM_FORM0_PREREG.md): the smallest canonical reader
- One breath: +-6 words x prime offset stamps, bundled, bound to the 12-digit register through one Householder unitary (RMS), read
  out vs the frozen round-2 codes.
- Control: F0-DLIN (dense linear readout; measurement only).
- Bars: F0-READ round 1 >= 0.4374 (NB anchor), both seeds (40%); F0-BEAT >= 0.4574 (20%).
- Descriptive: F0-FIT (train vs the prior loss 5.625), F0-WALL (DLIN - F0). F0W PASS.

## 2026-12-15 — VERDICT: Prism Form 0 F0-READ / F0-BEAT FAIL (both seeds); the input is the main wall
- F0 round 1 0.196 / 0.191 (bar 0.4374); DLIN 0.321 / 0.314; majority 0.368. All arms memorize train (EMA 0.013-0.043 vs prior 5.625).
- The frozen-code readout costs about 0.12 (DLIN - F0), but DLIN is below the majority class, so the input is the main wall.
  Form 0b (unjoin: ADD / BAG) is pinned and running.

## 2026-12-15 — VERDICT: Prism Form 0b F0b-UNJOIN PASS (+0.141 / +0.134), F0b-READ FAIL (ADD 0.337 / 0.325)
- Binding the register into the context was the main harm (the cross-join fence holds at the reader's door).
- The offset stamps help on both seeds and readouts (BAG - ADD -0.014 / -0.011 frozen, -0.052 / -0.049 DLIN).
- The frozen-code readout costs about 0.08 (ADD-DLIN 0.409 / 0.410). All arms still memorize.

## 2026-12-15 — Prism Form 0c PINNED before any run (docs/V3_PRISM_FORM0C_PREREG.md)
- ADD + a fixed log-frequency prior and/or 40% word dropout on the reader; PRIORDROP-DLIN control.
- Bars: READ PRIORDROP >= 0.4374 (35%), PRIOR and DROP each >= +0.020 over ADD (50% / 55%). F0cW PASS.

## 2026-12-15 — Prism Form 0d PINNED before any run (docs/V3_PRISM_FORM0D_PREREG.md): the map and the street names (Bryce's gut)
- Zero-GPU evidence:
  - Centroid-on-own-states 0.364 vs own frozen readout 0.331 (class 51: 0.709 vs 0.579).
  - The filler hypothesis is refuted (the reader trails NB most in cue-heavy windows).
  - NB: words carry its lead (words-only 0.408, number-only 0.367 = majority).
  - Class 51 ~ multiplied givens ("each", "times").
- Arms over the Form 0c PRIORDROP base: LANES (pooled + stamped), ZIP (parent+child codes), TREE (Welford centroid codes, rebuilt
  before eval), LANES+TREE.
- Bars: READ >= 0.4374 (30%), MAP and NAME >= +0.020 over base (40% / 50%). F0dW PASS.
- Ruling note: TREE's learned-vs-learned score is allowed in the reader (the PURE BT ruling covers the BT only).

## 2026-12-15 — VERDICT: Prism Form 0c READ / PRIOR / DROP all FAIL
- PRIORDROP 0.372 / 0.367 (bar 0.4374); PRIOR +0.003 / +0.006; DROP +0.016 / +0.034.
- The best canonical arm is PRIORDROP, the first canonical reader at about the majority class. The readout wall shrinks to
  0.011 / 0.028 under regularization.
- Census: filler refuted; the reader beats NB on rare classes and loses on class 51 (multiplied givens). Form 0d runs next.

## 2026-12-15 — Bryce's "caching" gut: zero-GPU read + Prism Form 0e PINNED before any run (docs/V3_PRISM_FORM0E_PREREG.md)
- Static reader x NB-cache product (untuned): 0.431-0.444 vs the cache's 0.437. Rare classes beat both halves; class 51 is dragged
  down. A static product cannot stack the two.
- Form 0e: the reader trained ON TOP of the cache (logits = reader + counted NB log posterior; leave-one-problem-out on train). Arms
  CACHE / DLIN x 2 seeds.
- Bar F0e-BEAT >= 0.4574 both seeds (30%). Cache witness PASS (LOO 9.5e-7); runner witness PASS.

## 2026-12-15 — VERDICT: Prism Form 0d READ / MAP / NAME all FAIL (decided by seed 0; remaining runs stopped)
- LANES 0.379 (+0.007), ZIP 0.358 (-0.014), TREE 0.306 (-0.066; train 0.746) vs base 0.372. Better names don't help; Tree codes
  crowd and hurt fit.
- Form 0e (reader on the cache) is running.

## 2026-12-15 — VERDICT: Prism Form 0e F0e-BEAT FAIL (CACHE s0 0.329 < cache alone 0.409; remaining runs stopped)
- A stacking overfit: the reader learned only as a cache corrector (alone 0.009). Its train-memorized corrections (spread 6.3 > cache
  5.2) override the cache on test.
- Form 0 family conclusion: the one-breath reader tops out near the majority class; the counted cache holds 0.437.
- Next (named): the cache as the floor; test whether the organs (pairs / M family, then Juliet) add over it, with cross-fit stacking.

## 2026-12-15 — Zero-GPU reads after Form 0e (descriptive), the brainstorm (twins / dancer / MC pi / disco ball / bounds), and Prism Form 0f PINNED
- Pairs over the cache: realistic -0.011, ceiling +0.061.
- Juliet joint 0.384 vs per-mention 0.386; vote over all states 0.36-0.37; ceiling 0.931. The discrete side can't amplify weak
  evidence.
- Context (logistic regression probe): window 0.464, + sentence 0.491, + question 0.451, + position 0.476 (NB 0.437).
- Frozen-phase bundles + one linear map: P=1024 window 0.457, + sentence 0.483 (found on test while exploring; descriptive). The
  learned-phase readers topped out at 0.38-0.41.
- The brainstorm's tie: counts and frozen phases are twins (a bundle of frozen phasors is a random projection of the counts).
- Form 0f: the frozen-tile reader (P=1024, window / non-word / sentence lanes, one linear map), fresh phase seeds 1 and 2.
  Bar >= 0.4574 both seeds (75%). F0fW PASS.
- Recorded: the linear readout becomes buildable forward once the word codes are frozen (my own pin's classification lifted).

## 2026-12-15 — Prism Form 0f VERDICT AS IMPLEMENTED: F0f-BEAT FAIL (0.349 / 0.414); suspected unconverged fit (mis-specified witness)
- Objectives 2.52 / 2.96 vs the witness's ~1.6; CV 0.440 / 0.421. The sklearn-optimum check is running. If confirmed, a named
  amendment re-runs on fresh phase seeds 3 and 4.

## 2026-12-16 — Prism Form 0f Amendment A PINNED: the defect confirmed (sklearn optimum on seed 1: 0.4869 vs the 600-step 0.349)
- A converged fit (witness at the run's own settings: objective 1.57388 vs 1.57383, agreement 0.996). C fixed at 0.001 (the train-only
  CV choice in all three prior runs).
- Fresh phase seeds 3 and 4; bar >= 0.4574 both (80%).
- Gut reads (12-16): squishy toy = the L2 spring / state replaced each breath; new cutting board = lanes, new blender = a converged
  optimizer; map-shuffle-reduce = how the cache and the Tree are counted.

## 2026-12-16 — VERDICT: Prism Form 0f Amendment A F0f-BEAT PASS (0.4822 / 0.4818 vs 0.4574; NB 0.4374)
- The first canonical reader to beat the counted cache: frozen-tile phases (P=1024), window / number / sentence lanes, one L2 linear
  map, converged fit. Rare classes 0.29 vs NB 0.19; class 51 0.81 vs 0.87.
- Stacked bowls (descriptive): prime-keyed lanes in one 1024 bundle 0.475 vs concat 0.483. P=3072 stacked 0.464 is an unexplained
  shape (texture rule: probe C and convergence first).
- Next: headroom reads (Juliet joint / vote, pairs) on this reader's posteriors.

## 2026-12-16 — Headroom on the frozen-tile reader (zero-GPU, descriptive; scripts/audit_f0f_juliet.py, prism_f0f_juliet.json)
- 585 Juliet problems / 1820 mentions, reader (phase seed 3) vs NB cache.
  - Per-mention round 1: 0.465 vs 0.410.
  - Juliet joint: 0.473 (+0.008, within noise; first time joint >= per-mention) vs 0.404.
  - Vote: 0.462 vs 0.406.
  - Oracle state: 0.931.
- **ANS (the argmax state's value == gold): 0.1145 vs NB 0.0667** (+0.048, about 3.5 SE). Also above NB-LOCAL with its pair term
  (0.0786) and above Form 1's F1-ANS bar line (0.0986). Descriptive, not a verdict.
- Reading: brighter per-mention evidence converts into right answers through Juliet. The bracket (0.47 readable vs 0.93 consistent) is
  measured. Next form: pin the reader + Juliet answer read with a bar, then pairs / the round-2 head over it.

## 2026-12-16 — THE GUT RULING (Bryce, carved): Claude has permission to follow its gut
- CLAUDE.md §3 + docs/CORE_THEORIES.md.
- The gut chooses what to build and try; bars decide what is true. Hunches are labelled as Claude's gut with their reason. Conflicts
  with a ruling are flagged. GPU runs go out under the standing word once witnesses pass.

## 2026-12-16 — Prism Weave W1 PINNED before any run (docs/V3_PRISM_WEAVE_W1_PREREG.md): weave, weave, weave
- Three passes: reader -> Juliet vote marginals -> notebook lane -> reader. Cross-fit; warm starts only from the same fold.
- Bars: W1-BRIDGE pass-1 ANS >= 0.0986 both seeds (75%); W1-WEAVE pass 3 - pass 1 >= +0.020 both (35%).
- Claude's gut, labelled (the gut ruling): weave before the fine-role head. Witnesses: smoke PASS, warm-start PASS.

## 2026-12-16 — Bryce's Slay-the-Spire gut: the synergy table (zero-GPU, descriptive; prism_synergy.json) — a negative on the form
- A counted pairwise PMI over train round-2 roles, added to Juliet's state scores, hurts badly: ANS 0.115 -> 0.041 / 0.033 / 0.017
  (lam 0.5 / 1 / 2); synergy alone 0.012.
- PMI overrates rare pairs (one co-occurrence over two small marginals), and Juliet's state lists are full of exotic role
  combinations. Closes the form, not the idea.
- Next form: shrink each pair's score by its evidence, n/(n+kappa) (the ledger's shrinkage form).
- Already canon: the ATOMS ruling (the Tree stores 2-4 op fragments) and the schema miner. Synergy = whether the atoms go together.

## 2026-12-16 — Synergy table, shrunk form (zero-GPU, descriptive; prism_synergy_k5 / _k20.json) — no gain; closes the co-occurrence form
- PMI x n/(n+kappa). The collapse is gone, but nothing beats the reader alone (ANS 0.1145).
  - kappa 5: lam 0.5 / 1 / 2 -> 0.1128 / 0.0872 / 0.0752.
  - kappa 20: lam 0.5 / 1 / 2 -> 0.1060 / 0.0974 / 0.0855.
  - Synergy alone: 0.060 / 0.038.
- Reading: whole-problem role co-occurrence is a weak, non-specific prior. Juliet's states already enforce the structural part (which
  givens combine in which factor). Real synergy is structural, at the atom level ("these two feed the same factor"), which is what
  the pair messages and the weave target. The game image stands; this counting form of it is closed.

## 2026-12-16 — PERF: the L-BFGS fitter (Prism W1 Amendment L) — witness PASS; one W1 pass ~8,000 s -> ~2-3 min
- The W1 Adam run was stopped after seed 5 pass 1 (ANS 0.106, banked as descriptive) on Bryce's word.
- scripts/prism_lbfgs.py:
  - GPU L-BFGS with a hand-written loss and gradient, one problem at a time.
  - Absent classes are masked (sklearn's form).
- Witness PASS: within 0.0005 of sklearn's optimum, agreement >= 0.996, warm == cold within 0.001.
- Lessons, held for the engineering substrate:
  1. Pad odd shapes and use the A.T @ B matmul layout (5-15x).
  2. Lazy-graph ordering: materialise reads before overwriting the buffers they read. It silently zeroed L-BFGS's curvature
     pairs. The tell: identical results across history sizes.
  3. Batching small problems can lose: a shared line search, and wider shapes.
  4. BEAM=2 does not finish in 20 min on these shapes.

## 2026-12-16 — Prism Weave W1 VERDICT (L-BFGS runs): BRIDGE PASS, WEAVE FAIL as pinned (+0.0205 / +0.0171)
- ANS by pass:
  - Seed 5: 0.104 / 0.123 / 0.125.
  - Seed 6: 0.113 / 0.128 / 0.130.
  - The bar is +0.020 on both seeds; seed 6 is 0.003 short.
- Consistent on both seeds (descriptive):
  - The write-back lifts ANS, r1 (+0.013 to +0.015) and OOF r1.
  - Saturates after one write-back: pass 3 adds +0.002.
- The weave is real but small. Next: the fine-role head, then the weave over it.
- The whole run took about 15 min (the L-BFGS fitter); the Adam rule took about 13 h.

## 2026-12-16 — Prism F2 PINNED before any run (docs/V3_PRISM_FINE_F2_PREREG.md): the fine-role head under the weave
- Bars, on the same phase seeds 5 and 6 as the coarse W1L runs:
  - F2-READ: fine pass-1 ANS beats coarse pass-1 ANS by >= +0.020 on both seeds (45%).
  - F2-LOOM: the same at pass 3 (40%).
- Claude's gut, labelled: fine evidence breaks ties among states that share every coarse role.
- Smoke PASS. Fixture fact: 1.3% of test mentions carry a fine colour unseen in train.

## 2026-12-16 — Prism F2 VERDICT: F2-READ PASS (+0.027 / +0.026 over the coarse head); F2-LOOM FAIL (+0.014 / +0.034)
- Juliet scored with fine colours lifts pass-1 ANS on both seeds: 0.132 / 0.139 vs coarse 0.104 / 0.113.
- Fine test accuracy is 0.35-0.37 (NB 0.305). Coarse accuracy read through the fine head loses nothing.
- The weave over fine is inconsistent: +0.007 / +0.026. Best read: seed 6 pass 3, ANS 0.164 (descriptive).
- Next: pair messages over the fine weave.

## 2026-12-16 — Pairs + temperature headroom over the fine head (zero-GPU, pinned 99c4699f): MIXED; pairs parked, temperature closed
- The F2 dump re-run (W1_DUMP) reproduces every banked F2 ANS exactly.
- Stacker deltas over STACK0, pass 1:
  - REAL (partners' predicted fine roles): +0.0085 / -0.0051.
  - ORACLE (partners' gold roles): +0.043 / +0.038.
- At pass 3, REAL is -0.005 / +0.007 and ORACLE +0.031 / +0.024.
- PAIRS GO fails. DIM PARTNERS misses its ORACLE clause by 0.002 on seed 6, so the result is mixed.
- Temperature: train OOF picks tau <= 1 (sharper or unchanged); the test marginal is unmoved. The votes are not spiky: the argmax
  state's mean weight is 0.16-0.27.
- Claude's gut, labelled: brightness is the bottleneck. Next: brighten the reader (the P=3072 C/convergence probe owed by the
  texture rule). Pairs return when per-mention accuracy rises.

## 2026-12-17 — Two-trees headroom (zero-GPU; pinned 9b64b602, Amendment A): NO WAKE; the tail is relational
- Bryce's gut (Welford-grown Trees, leaf contracts, parent = centroid of the family; "musical keys, reflections, 2 Trees").
- The contract parts were measured exact from the WL definition: 34 parts, median 3 per leaf. 91% of rare leaves are built from
  common parts.
- Welford leaf centroids shrunk toward the family tree, the contract tree, or both, then fused with F2. The rare band (< 100)
  gains +0.000 on both seeds. The centroid reader alone reaches 0.29, against LR's 0.35.
- Amendment A: the pinned tau grid hit its edge, and every arm predicted the majority leaf. The grid was extended. A test peek at
  the no-shrink arm is disclosed in the prereg.
- Relay arithmetic confirmed: 50.8% of Juliet problems carry a tail mention, and their ANS is 0.08-0.09 vs 0.18.
- Claude's gut (flagged deviation from the pinned next step): the rare leaves differ by relational facts the local lanes can't
  see. Next: a zero-GPU read of a linear parts head (Juliet scores states by contract parts).

## 2026-12-17 — Parts head (zero-GPU; pinned 296f71ac): NO WAKE; the parts are readable (AUC 0.70-0.91), the conjunction is not
- Leaves are exactly their multisets of 26 relational contract parts. Counts are needed: presence alone collides on 80.7% of test
  mentions. This corrects two-trees' "34 parts".
- A count head per part, Juliet scoring leaves by parts. FUSED - LR on the tail band (< 100) is -0.005 / +0.000. PARTS alone
  reaches 0.331 / 0.336 fine accuracy (LR 0.350 / 0.347).
- Parts map (seed 5): AUC of P(part) is 0.70-0.91, and tail mentions are about as readable. All counts are right on 17% of
  mentions and 0.8% of tail mentions. The conjunction (dataflow) is what's missing. Argmax recall understated the parts (the
  0.5 threshold at low prevalence); AUC is the instrument.
- Next (pinned): brighter relational features. The evidence that a mention's step-mates are what's missing now comes from four
  reads: the pair oracle, the lens census, two-trees and the parts map.

## 2026-12-17 — Resonance read (zero-GPU; pinned 0be0a7a8): NO RING; gold pair links are worth +0.04 ANS
- Bryce's gut, "missing a vibration or resonance", and the relay's bundle_A x conj(bundle_B). A pair model scored Juliet's per-pair
  bits.
- Pair AUC: TEXT 0.658, RES-S 0.662, and the bound product (RES-B) 0.637 / 0.620, BELOW text. Test ANS: no arm lifts it (-0.002 /
  -0.010).
- ORACLE pair links: ANS 0.174 / 0.179 (+0.04).
- A vocabulary asymmetry flatters the wide bound product in train cross-validation (out-of-fold ANS up, test down).
- Next: Bryce's "choke up on the bat", the short-swing pair read (unit match, adjacent cues).

## 2026-12-17 — Choke-up read (zero-GPU; pinned 82a2d13d): NO RING; the surface-text pair ceiling is about AUC 0.66
- Bryce's "choke up on the bat": unit match, adjacent cues and +-2 shared words. Pair AUC 0.665 vs TEXT 0.658 (+0.007; the bar
  is +0.02). ANS +0.002 / -0.007.
- The short swing beats the wide bound product (0.637 / 0.620) but not the bar. Five pair forms now top out near 0.66.
- The pair line from surface text closes for now. Gold links are worth +0.04 ANS.

## 2026-12-17 — Radius read (zero-GPU; pinned): NO for Juliet's vote; radius reads confidence (top quartile 2.5x the bottom)
- Bryce's "confidence from radius": weight each mention's vote by rho^alpha, where rho is the radius of its soft notebook phasor.
  Pass-1 test ANS -0.002 / +0.002, with alpha chosen on train.
- The top-radius quartile is right 0.51-0.53, the bottom 0.20-0.24. Log-probabilities already carry it, so weighting
  double-counts.
- The radius belongs in the write-back and the commit dial, not the sum.

## 2026-12-17 — Prism CRF (pinned 381e5b98; witnesses PASS): CRF-GO FAIL (+0.003 / +0.019); the structured loss memorizes
- The reader was trained on Juliet's choice: a state softmax over gold + near-miss competitors; target = the gold structure, not
  the answer (nursery-rule flag recorded).
- Test ANS 0.1350 / 0.1573 vs F2 0.1316 / 0.1385. Over its own MU = 0: +0.000 / +0.021. The seeds disagree; nothing is claimed.
- Train: the gold state tops its list 98% (MU = 0: 45%), train ANS 0.30 -> 0.59, test fine accuracy -0.05. 1.74M weights memorize
  1,629 problems' choices.
- Next: choke up on the loss. A few dozen shared weights under the structured loss, MU by out-of-fold ANS.
- Ops: unattended python3.12 upgrade stripped the AM setcap (fixed by setup_am_driver.sh); `tee /dev/stderr` fails under systemd.

## 2026-12-17 — Glare read (zero-GPU; pinned 528b65ef): NO (-0.010 / +0.009); the tail is empty, not hidden
- Bryce's gut, "glare on the glass": subtract beta * log leaf frequency (logit adjustment) before Juliet sums; beta by train
  out-of-fold ANS (0.5 / 0.25).
- Pass-1 test ANS 0.1214 / 0.1470 vs 0.1316 / 0.1385. Train OOF gains +0.004 to +0.009; test scatters around zero.
- Rare leaves (< 30) gain 0.000 -> 0.004-0.008 while common leaves lose 3-7 points: nothing was behind the glare.

## 2026-12-17 — Canyon census (zero-GPU; pinned 528b65ef): MIXED by the rule, read as closed; the swells are one wave
- Whole-signal stack READER + PARTS + PAIRS - PRIOR on a fixed grid. Test ceiling (a deliberate peek) +0.010 / +0.012; the
  train-chosen point -0.002 / +0.009.
- READER~PARTS gold-margin Spearman 0.84 (one wave); PAIRS independent but standalone ANS 0.007.
- Gut (labelled): the clutch (few-weight structured loss) is held. The long tail needs new evidence, not a new mix.

## 2026-12-17 — Knots read (zero-GPU instrument; pinned 18ff274c): KNOT GO, CROSSING +0.036 ANS (paired SE 0.013)
- Bryce's gut, "knots": the reader's +-6 window had no word order and deleted every neighbouring number.
- Sparse-LR instrument, fine head: BASE 0.133 (F2 sits at 0.132 / 0.138); OVER-UNDER (side tags, +-1/+-2 tokens) 0.145 (+0.012);
  CROSSING (+ bridge words to the nearest number each side, bridge key, neighbour decade, unit match) 0.169 (+0.036).
- Tail problems 0.084 -> 0.141; the 30-100 band 0.049 -> 0.093; leaves seen < 30 times stay ~0.
- The first new-evidence read to clear the bar after eight re-mix reads that didn't. Next: the F2 refit with a fourth frozen-code lane, seeds 5/6.

## 2026-12-17 — F2K, the knot lane in the reader (GPU; Amendment A d93c8e44): MIXED (+0.014 / +0.021 at pass 1); enters as base (gut)
- F2 + a fourth frozen-code lane of the knot keys. Pass-1 ANS 0.1453 / 0.1590 vs F2 0.1316 / 0.1385 (paired SE ~0.011).
- Fine accuracy up on every band, every seed and pass; ANS never down. Seed 6's write-back passes catch up (pass 3 +0.003); seed 5 holds (+0.012).
- The instrument read +0.036: one 1,024-phasor lane for ~21k keys is a random projection that blurs the per-key crossing weights.
- Gut (labelled): the knot lane is the new reader base, verdict stated as mixed. Next: the crossing in its own (or a wider) lane.

## 2026-12-17 — F2X, the crossing on its own lane (GPU; Amendment B): MIXED (+0.012 / +0.026 at pass 1); ~= F2K
- Pass-1 ANS 0.1436 / 0.1641 vs F2 0.1316 / 0.1385; vs the shared lane (F2K) -0.002 / +0.005 (SE ~0.010).
- Seed 5's CV picked C 0.0003 over 0.001 by 0.0004 (a tie), shifting accuracy to common leaves; its split effect is confounded.
- Gut (labelled): F2X is the reader base (disjoint planes; never below F2K like for like). Next reader runs pin C = 0.001.
- Ops: an OOM kill (two CPU reads at ~10 workers beside the GPU run; ~1.6 GB per 283-class L-BFGS fit). CPU reads now run one at a time.

## 2026-12-17 — Keys census (zero-GPU; pinned): KEY HEADROOM. The gold set of parents takes ANS 0.14-0.16 -> 0.45-0.46
- Bryce's gut "musical notes / keys": a problem-level key (which round-1 classes sound) as an oracle filter on Juliet's states (F2X).
- K-SIZE (5 values) +0.051 / +0.041; K-SET (512) +0.304 / +0.299; K-BAG +0.313 / +0.304; fine set (reference) +0.35.
- Juliet's failures are mostly chords in the wrong key. 86% of test K-SET keys occur in train. Next: a key reader from whole-problem text.

## 2026-12-17 — Lens read (zero-GPU instrument; pinned 1da472df): NO (-0.022 vs CROSSING, SE 0.012); the rings over-fit
- Bryce's gut "lenses, stretch not tear": side x log-distance rings over the whole sentence + the crossing on rings, no far cut-off.
- 60,678 keys; train CV picked the loosest C (1.0); train OOF +0.006, test 0.1470 vs 0.1692. The hard window was not the limit.

## 2026-12-17 — Key reader (zero-GPU; Amendment A 4223f8fd): MIXED (+0.012 / +0.003); the oracle's +0.30 is mostly unhearable
- Whole-problem text -> p(each round-1 class sounds) (mean AUC 0.743) and p(how many) (0.532 vs majority 0.485). Juliet adds the key.
- Test ANS 0.1556 / 0.1675 vs F2X 0.1436 / 0.1641; set-only +0.000 / -0.002; size-only +0.003 / -0.005.
- The oracle census was partly circular (the parent set is much of the answer's structure). Key line held, not closed.

## 2026-12-17 — Couples read (zero-GPU instrument; pinned 40eead56): NO by the rule; the U-Net level couples beat JOINT on all arms
- Bryce's "Romeo and Juliet couples, map shuffle reduce", "mixed doubles", "the unet". Chosen level/ECHO +0.0085 (SE 0.012).
- Band couples (WIN/SENT/ORDER/CROSS) lose to one joint reader on every arm (-0.024 to -0.051); shuffles lift map-only +0.02-0.03.
- Level couples (COARSE + FINE) +0.009 to +0.014 on all five arms; adding the coarse vote alone gives +0.010.
- Self-echo = JOINT exactly; likely because reading back only your own decode cannot change the decision (unverified; check queued).

## 2026-12-17 — Bind (GPU; pinned cfceb4f9): BIND NO (-0.039 / -0.024 vs control); the control confirms the crossing lane
- F2B (roles on planes, one code per word, sharing left to the L2 penalty) over-fits: train objective 1.68, test below control.
  The no-cross-join principle is not refuted by this form; the next form ties the readout's word weights across roles.
- Control F2X at C = 0.001 (pre-committed): pass-1 ANS 0.1658 / 0.1641 vs F2 0.1316 / 0.1385 = +0.034 / +0.026 (SE ~0.012),
  both over +0.020. A confirmation run, not a retroactive GO for Amendment B. F2X at C = 0.001 is the base; best pass 0.1761.
- Changing only C moved seed 5 by 0.022: hyperparameter noise is the size of the bar.
- Ops: the harvest read's HARVEST fit was killed by the harness under memory pressure (tree keys ~3x the features); not restarted.

## 2026-12-18 — TWO TREES adopted (Bryce): Prism reader FROZEN as baseline (F2X at C = 0.001, 0.1658 / 0.1641)
- Concept tree + transformation tree, Welford per node merged by Chan's formula (map -> shuffle -> reduce, exact in any order);
  splits only when the data pays; motifs = upper transformation nodes with typed slots (no cross join), gated by count; problems
  never stored; the per-problem register is volatile.

## 2026-12-18 — Template retrieval census (zero-GPU; pinned 20b600ad): NOT YET; raw-text neighbours are worse than popularity
- recall@10 of the fine-leaf bag: BOW 0.214, CHORD 0.185, BOTH 0.239 vs POP 0.345; Juliet + retrieved prior -0.007 / +0.002.
- Surface similarity matches TOPIC, which is independent of the math: the concept plane must be projected out before the
  transformation plane can be matched (the binding theorem, in data). The top-50 templates per mention count cover 55% of test.
- Next: split the vocabulary between the trees by information about the template (out-of-fold), retrieve on the transformation plane.

## 2026-12-18 — Motif census (zero-GPU; Bryce's "combine several common motifs per problem"): NO as pinned; composition closes the world
- 32 one-step motifs (op + argument kinds + result kind) compose 100% of test problems (25 cover 96%); 98.9% of test two-step
  chords occur in train; only 54.7% of test whole shapes do. Top-50 M2 covers 0.296 (bar 0.80 was mis-set: 422 chords).
- Problems are ~3.4 steps; the combinations are mostly unique (764 of 1,026 once): store the steps, compose the problem.

## 2026-12-18 — Retrieval Amendment A (transformation plane by out-of-fold MI): NOT YET; the data split the trees itself
- Top template-telling words: each as to if than many more half twice total times; bottom: wedding albert crates orchard piano.
- Recall@10 0.214 -> 0.267 (POP 0.345); Juliet +0.000 / -0.007. Whole-problem retrieval closed as a form (open world: 45% of
  test shapes unseen); the unit is the step. Next: step recognition at the operator moment.

## 2026-12-18 — Step recognition (zero-GPU; oracle wiring): MIXED (OP +0.138, bar +0.15; chain steps +0.195, bar +0.10)
- OP 0.498 (structure prior) -> 0.636 with window words; mixed chain 0.374 -> 0.569. The data's operator words, unedited:
  add more/altogether/total; sub less/fewer/left/remaining/difference; mul times/each/per/dozen; div half/into/every/average.
- Errors are DIRECTION (div->mul 124/364: "each/per"; sub->add 105/333: "more/than"): a word bound to roles, not a bag.

## 2026-12-18 — Steps with roles (A: +0.029 MIXED; B, concept-plane units: +0.0005 NO): surface units do not decide direction
- Direction errors (each/per -> mul or div; more/than -> add or sub) do not yield to units read off the text; the weight goes to
  memorised nouns. Descriptive (unpinned): top-2 OP 0.848; every step of a problem within top-2: 0.624 (top-1: 0.285), ~20
  assignments per problem: the reader narrows to the inverse pair, the solver should decide it (ALTERNATION). Next: beam + solver.

## 2026-12-18 — Beam + solver census (zero-GPU; oracle wiring): MIXED (+0.062: 0.296 -> 0.357); beam ceiling 0.639
- Top-2 op beam, exact executor (oracle ops 1.000), select the most probable non-negative integral answer. The check leaves a
  median of 4 candidate answers: the gap to the ceiling is selection. Next: a second witness (Juliet's role score) to dispose.

## 2026-12-18 — Second witnesses for the solver (zero-GPU; oracle wiring): NO by the rule (JULIET +0.029, bar 0.03)
- Chord counts +0.006 (frequency cannot split an inverse pair); frozen Juliet role colours +0.029 on both seeds: 0.357 -> 0.387
  of a 0.639 ceiling. Selection parked with its numbers; direction is a binding read at the step. Next: the wiring read.

## 2026-12-18 — Wiring read (zero-GPU): MIXED (leaf pair TOP-1 0.567, LEAF-SET 0.483 on >= 3 givens); proximity 0.525 / 0.425
- Text adds +0.04 over nearest-mentions; degrades with givens (0.60 / 0.55 / 0.48 at 3 / 4 / 5); reuse barely readable.
  17.5% of leaf pairs are associativity-ambiguous (TOP-1 under-counts). Wiring + direction = ordered binding: the bottleneck.

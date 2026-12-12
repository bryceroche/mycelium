# The PURE Breathing Transformer on GSM8K — first form (pinned before any run, 2026-12-12 12:48)

**Source:** Bryce 12-12: "message passing for the win. lets commit to a pure breathing transformer NO MLP, NO ROPE, NO residual stream,
NO dot product. instead we have: two trees, two clocks, T256 bus and notebook, and resonating waves with phase binding and unbinding."
Word given for the stamped-notebook lens (the census, `docs/V3_CLOCKS_LENS_PREREG.md` §5: ~3/4 of wrong picks are DATAFLOW). Bryce's
answers 12-12: attention is replaced by CONJUGATE UNBIND; the ruling covers the BT, not the reader (the student's states are the input).

## 1. Operational definitions (pinned; flagged to Bryce, his to overrule)
- **No dot product:** learned content never meets learned content in a score. Contents meet only by BINDING (elementwise complex product);
  every score is a cleanup against FROZEN clock codes (prime stamps, fixed op codes). Honest note: unbind-then-cleanup through a
  superposed bus equals the content match plus crosstalk (~1/sqrt(P)); what the rule removes is learned-vs-learned similarity search,
  not multiplication. Single linear maps (projections, no hidden layer) are allowed.
- **No residual stream:** the step state is REPLACED each breath (z <- unit(z0 * unit(M_r read))), never accumulated.
- **No RoPE / learned position:** addresses are prime-clock stamps (frozen); the step's identity is its stamp.
- **No MLP:** no hidden layer anywhere; the only nonlinearity is the unit-circle projection.

## 2. The form (`mycelium/wave_v3/pure_bt.py`, arm S3_PBT; P = 256 planes, 3 weight-tied breaths)
- PRIME CLOCK: slot n stamped by gears 3,5,7,11,13 (harmonics cycled over 256 planes; unique below 15,015).
- Three superposed buses: text numbers, the NOTEBOOK (prior steps), constants; packets = stamp * content.
- NOTEBOOK MESSAGES: a step's packet = op code * cert code * unit(bundle of the contents of the operands it consumed: first-use tokens
  from the consumed marks, earlier results recursively).
- Breath: query -> unbind each bus with conj(query) -> cleanup vs stamps -> soft stamp -> unbind with conj(soft stamp) = the CONTENT read.
- Readouts: op = cleanup vs frozen op codes; pointers a/b = bus cleanup with their own queries (same 219-slot layout as S3-Ctrl).
- Same inputs, loss, schedule (3000 steps, bs 64, lr 1e-3) and non-oracle decode as S3-Ctrl. **Params 1,719,299 vs S3-Ctrl 1,154,181
  (+49%, mostly the 2048 -> 256 complex content projection).**
- NOT in this form (stated): the two TREES and the LOG-10 clock (they need a tree road with levels; the GSM8K step decoder has none);
  radius-as-confidence (unit phasors only).
- CPU gates (PASS): every parameter has a live gradient; causal (steps <= k unchanged when steps > k are altered); stamps distinct (max
  cross-similarity 0.569).

## 3. Arms
S3-PBT seeds 2026, 2027; placebo **S3-PBT0** seed 2026 (notebook packets carry op * cert only: NO messages). Comparator: banked S3-Ctrl
2026 / 2027 (step_all 0.1921 / 0.2009).

## 4. Bars (`scripts/eval_wave_v3_pure_bt_verdict.py`)
- **PB-1 PARITY** (the gate for building the pure form forward on GSM8K): mean TEST step_all(S3-PBT) >= mean(S3-Ctrl) - 0.020.
- **PB-2 DATAFLOW** (the census's wall): P(pointers right | op right, k >= 1), mean S3-PBT - S3-Ctrl >= +0.020, both seeds above the Ctrl mean.
- **PB-3 MESSAGES CARRY:** S3-PBT 2026 - S3-PBT0 2026 on the PB-2 quantity >= +0.030.
- Reported: the census classes per arm (SOURCE / ADDRESS / SWAP / FOCUS / NEAR); k = 0 vs k >= 1; step_op, step_ptr, ans.
- **PREDICTIONS:** PB-1 FAIL 55% (a first form; no trained encoder over the reader; bus crosstalk); PB-2 FAIL 60%; PB-3 PASS 50%.

## 5. Kill / next
A PB-1 FAIL closes this FORM, not the line (patience charter). Named next forms: a wider bus (P = 512, crosstalk), more breaths,
radius = confidence, re-use-aware messages (the consumed marks record first use only), then the tree road (two trees + the log-10 clock).
Scope: TEST 1,012 items, one decoder chassis, two seeds + one placebo seed.

## 6. Canonical-compliance note (added 2026-12-12 after pinning, before any result; bars unchanged)
`docs/BREATHING_TRANSFORMER_CANONICAL.md` (Bryce, 12-12) adds NO DENSE WEIGHT MATRICES (reflections and unitary permutations only).
This form's complex maps (M_q, M_r, M_a, M_b, M_o) and the 2048 -> 256 content projection are dense, so S3-PBT is a DIAGNOSTIC
CONTROL for message passing on a prime-stamped bus, not a canonical BT component. The bars are read exactly as pinned; the canonical
form replaces the dense maps with Householder reflections / unitary permutations.

## 7. Verdict (2026-12-12 13:22; `docs/artifacts/wave_v3_pure_bt_verdict.json`): **PB-1 FAIL, PB-2 FAIL, PB-3 FAIL -> this form CLOSES**
| arm | step_op | step_ptr | step_all | P(M \| U=1) k=0 / k>=1 | ORIG step_all (train-like) |
|---|---|---|---|---|---|
| S3-Ctrl 2026 / 2027 | 0.523 / 0.519 | 0.242 / 0.251 | 0.192 / 0.201 | 0.457 / 0.324 ; 0.458 / 0.352 | (S3-Sil-era chassis: 0.43) |
| S3-PBT 2026 / 2027 | 0.318 / 0.325 | 0.086 / 0.078 | **0.032 / 0.031** | 0.147 / 0.071 ; 0.129 / 0.074 | 0.050 / 0.053 |
| S3-PBT0 2026 | 0.342 | 0.098 | 0.040 | 0.146 / 0.096 | — |
- PB-1: −0.165 (bar −0.020). PB-2: −0.266. PB-3: PBT − PBT0 = −0.025 (bar +0.030; the placebo is ahead by ~1 SE). Predictions: PB-1
  FAIL right, PB-2 FAIL right, PB-3 PASS miss.
- **READ: the form UNDERFITS its own training data** (final train loss 4.29–4.39 vs the chassis' 2.89; ORIG step_all 0.05 vs 0.43), so it
  is not a decode bug. The op head barely learned (predicts × on 76% of steps vs 38% gold). **Diagnosis (representability): the buses
  carry only NUMBER tokens, so the question's words never reach the step state** (S3-Ctrl's decoder cross-attends every token). Message
  passing could not matter on a starved state. Next form: the canonical form with the sentence context bus (`docs/V3_CANONICAL_BT_PREREG.md`).

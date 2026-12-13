# The canonical wave engine on the rel-DSL depth split (pinned before any run, 2026-12-12 14:49)

**Source:** Bryce 12-12 ("word given for the queue!"): no MLP end to end, no conventional reader, the engine reads typed structure only,
start structure-native (canonical doc §12). Code: `scripts/run_rel_dsl_pure.py`; data/executor: `mycelium/rel_dsl.py`.

## 0. Ground truth (verified before pinning)
- `mycelium/rel_dsl.py` is a slim numpy extraction of the banked harness; witnessed identical: split sizes 47 / 384 / 3,052 / 988 with the
  same items; the RESULT-plan scores equal to the banked values exactly; batch arrays + anonymous symbol draws identical to the harness
  (5 batches); the gold plan scores 1.000 on DEEP.
- **The trivial floor is high:** the RESULT plan (each derived var -> the factor it is the result of) scores DEEP **0.855** (SHALLOW 0.935).
- **The comparator:** banked TGNOTEBOOK (MHA breath, no MLP, phase binding + the notebook; 742,976 params), cov 0.03125: DEEP
  **0.9534 / 0.9858** (s0 / s1), mean 0.9696. Training set at this rung: **47 structures**.

## 1. The engine (canonical; checked against the canonical doc's §11)
- Reads the factor graph only (anonymous symbol phases, role phases, op / flag phases = codebooks). No dot-product attention: messages
  travel along the factor graph by phase binding (var -> factor: bind with role, bundle; factor -> var: conjugate-unbind the role,
  bundle). No dense matrix: every map is a unitary of 4 complex Householder reflections + a diagonal phase. No residual: the var state is
  replaced each breath (anchor * notebook code * unitary(messages)). Scores only against a frozen code.
- **The Rainbow Prism (front bookend over structure):** the graph Fourier transform of each problem's factor graph (normalized Laplacian
  eigenbasis; no learned weights; exactly invertible). Decade bands (the log-10 gears): red [0, 0.1), green [0.1, 1), violet [1, 2].
  Breaths 0–3 see red, 4–6 red + green, 7–9 all (coarse to fine).
- **The notebook (alternation):** a var's chosen factor fires iff its other vars are known (the executor's rule, no gradient); a fired
  var is bound with the known code * the PRIME-CLOCK stamp of its breath (the wave packet).
- Same data, loss (set-valued log-marginal over all breaths), batch 64, lr 3e-4, 8000 steps, 10 breaths, grad-norm clip 1.0 as the
  comparator. P = 256 planes.
- Not in this form (stated): the two trees, the R&J couples, the 7-tier rotation, the snap, the pilot, the nursery loss.

## 2. Arms
PURE s0, s1; NOPRISM s0 (anchors full-band every breath); PLACEBO s0 (messages along a RELABELLED graph: each item's factors permuted for
message passing; anchors, pointer mask and targets stay true).

## 3. Bars (`scripts/eval_rel_dsl_pure_verdict.py`)
- **RP-1 THE ENGINE LEARNS:** DEEP(PURE) >= 0.905 on BOTH seeds (the trivial floor 0.855 + 0.050).
- **RP-2 PARITY with the NOTEBOOK BT:** mean DEEP(PURE) >= 0.9696 − 0.020 = 0.9496.
- **RP-3 EDGES CARRY:** DEEP PURE s0 − PLACEBO s0 >= +0.030.
- **RP-4 THE PRISM:** DEEP PURE s0 − NOPRISM s0: HELPS >= +0.020; HURTS <= −0.020; else EQUIVALENT.
- Reported: TRAIN, SHALLOW, MID, DEEP by depth, params, the curve.
- **PREDICTIONS:** RP-1 PASS 50%; RP-2 FAIL 70%; RP-3 PASS 55%; RP-4 EQUIVALENT 50% / HURTS 30% / HELPS 20%.

## 4. Kill / next
RP-1 FAIL closes this form, not the line: the next form is named from the curve (train vs DEEP: underfit -> capacity / depth of the
unitaries; overfit -> the prism schedule and the anchors). Scope: 47 training structures, DEEP 988 items (SE ~0.006 at p ~0.96).

## 5. CPU gates (PASS, before any GPU run)
Prism bands sum to the identity on every real node set (max err 3.0e-08); all 3 forms: finite loss, live gradient on every parameter,
no 2-D parameter with both dims > 32 (codebooks are 32 x 256 at most); the forms differ (PURE vs NOPRISM, PURE vs PLACEBO).
**Params 18,177** (the comparator 742,976: 41x fewer).

## 6. Engineering amendment (before any arm result; tinygrad speed, Bryce 12-12 "iron out the quirks up front")
The first launch ran at 4.2 s/step (~37 h for the chain; one MEMVIOL under graph batching, relaunched with JIT=2). Stopped at step ~500
(no score read). Fixes, each verified to compute the SAME function on CPU:
1. Pointer score through the adjoint: Re<U_p(u * conj(t)), kappa> = Re<u * conj(t), U_p^H kappa> (U_p unitary), so the frozen code is
   pulled back once instead of pushing a (B,V,F,P) product through the reflections: logits |d| 1.2e-6, grads 8.7e-6 rel; 1451 -> 75
   GFLOP/step.
2. Fixed 24 x 24 shapes (one train JIT, one eval JIT at batch 256): padding inert (|d| = fp32 summation order, 1e-7..1e-6 per breath,
   plus notebook argmax near-ties at random init).
3. Parameter rows stored as separate parameters (rho, reflection vectors): a row slice's grad is padded to full shape and the pads fuse
   into one serial kernel (300 of 343 ms). Init draws pinned by one realize call at creation (tinygrad draws depend on realize order);
   logits identical, grads 4.5e-7 rel vs the stacked form at the same draws.
Result: 0.22 s/step device (19x). Engine, data, loss, bars unchanged. Logging: progress every 500 steps.

## 7. VERDICT (2026-12-13; docs/artifacts/rel_dsl_pure_verdict.json): RP-1 FAIL, RP-2 FAIL, RP-3 FAIL, RP-4 EQUIVALENT
| arm | TRAIN | SHALLOW | MID | DEEP |
|---|---|---|---|---|
| PURE s0 | 0.340 | 0.258 | 0.121 | 0.013 |
| PURE s1 | 0.340 | 0.273 | 0.124 | 0.013 |
| NOPRISM s0 | 0.362 | 0.318 | 0.114 | 0.013 |
| PLACEBO s0 | 0.298 | 0.279 | 0.106 | 0.017 |
Trivial result plan DEEP 0.855; NOTEBOOK BT 0.953 / 0.986. The engine does not fit its own 47 training structures (TRAIN 0.34).
**Autopsy (zero-GPU, PURE s0 checkpoint):** per-var correct 0.74 TRAIN / 0.64 DEEP, but it picks the factor the var is the RESULT of
only 0.56 of the time with ~1.8 candidates per var (≈ chance) although that factor is gold for 0.76 / 0.83. Breath 0 ≈ breath 9
(the breaths add nothing). Reading: a REPRESENTABILITY gap: every score is a product of content phases, and the factor's anchor (a
bundle of freshly drawn symbol phases) multiplies through, so there is no route for an input-independent preference such as "the
result role wins". Per the representability law the next form opens the route structurally (e.g. a per-role score term against a
frozen code), it does not add training. Predictions were RP-1 PASS 50% (missed), RP-2 FAIL 70%, RP-3 PASS 55% (missed).

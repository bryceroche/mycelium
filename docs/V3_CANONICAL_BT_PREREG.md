# The CANONICAL Breathing Transformer, first form: reflections + the sentence context bus (pinned before any run, 2026-12-12 13:22)

**Source:** Bryce 12-12, "word given for the canonical form with reflections!" Canonical doc: `docs/BREATHING_TRANSFORMER_CANONICAL.md`
(no dense weight matrices: reflections and unitary permutations). Pinned after the S3-PBT verdict (`docs/V3_PURE_BT_PREREG.md` §7:
underfit; diagnosis = the buses carried only number tokens).

## 1. The form (`mycelium/wave_v3/pure_bt.py`, mode `pbtr`, arm S3_PBTR)
- **No dense weight matrix anywhere in the BT.** Every complex map (query, read, pointer a/b, op) = 4 complex Householder reflections
  H = I − 2vv^H/|v|^2 then a diagonal phase e^{iα} (unitary: norm preserved to 7e-7). The reader -> BT entry = 16 real reflections of the
  2048-d reader state, then a FIXED fold (2048 -> 4 blocks summed -> 256 complex planes). Params **59,651** (S3-Ctrl 1,154,181: 19x fewer).
- **The CONTEXT BUS (the U-Net collapse; the starvation fix):** each sentence collapses to ONE packet (the bundle of its tokens' contents),
  stamped by the prime clock (slots 219..234, 16 sentence slots; max sentence id 12). Each breath's read may select a sentence, not
  only an operand. Pointer readouts are unchanged (219 slots).
- Everything else as S3-PBT (prime-stamped T256 buses, notebook messages, conjugate unbind, replaced state, 3 weight-tied breaths, same
  loss / schedule / non-oracle decode).
- Not in this form (stated): the two trees, the log-10 clock, R&J couples, the 7-tier rotation, the snap, the nursery loss, the pilot.
  The loss is still the step-program loss shared with S3-Ctrl (a local step loss, not an answer-only loss).
- **Dense twin S3_PBTD (mode `pbtd`):** identical incl. the context bus, but dense complex maps + dense content projection (1,719,299
  params): isolates what the reflections cost. A diagnostic control by construction.
- CPU gates (PASS): old forms bit-identical to the committed version; live grads on every parameter; causal; unitary; no 2-D parameter
  with both dims > 32.

## 2. Arms: S3-PBTR 2026, 2027; S3-PBTD 2026. Comparators: banked S3-Ctrl 2026 / 2027, banked S3-PBT 2026 / 2027.

## 3. Bars (`scripts/eval_wave_v3_canonical_bt_verdict.py`)
- **CR-1 THE STARVATION DIAGNOSIS:** S3-PBTD 2026 − mean(S3-PBT) >= +0.050 on TEST step_all AND >= +0.050 on TEST step_op.
- **CR-2 WHAT REFLECTIONS COST:** mean(S3-PBTR) − S3-PBTD 2026 on step_all: HELPS >= +0.020; HURTS <= −0.020; else EQUIVALENT.
- **CR-3 PARITY:** mean(S3-PBTR) >= mean(S3-Ctrl) − 0.020 on step_all.
- Reported: ORIG (train-like) step_all, step_op, predicted op distribution, the census classes, params.
- **PREDICTIONS:** CR-1 PASS 60%. CR-2 HURTS 55% / EQUIVALENT 35% / HELPS 10%. CR-3 FAIL 85%.

## 4. Kill / next
CR-1 FAIL -> the starvation diagnosis is wrong or incomplete (next read: per-token context, or crosstalk on the buses). CR-2 HURTS -> the
next canonical form adds reflections / unitary permutations (depth, then the 7-tier rotation as a permutation) before any organ. CR-3
FAIL closes this form, not the line. Scope: TEST 1,012 items, two seeds of the canonical arm, one seed of the dense twin.

## 5. Verdict (2026-12-12 14:17; `docs/artifacts/wave_v3_canonical_bt_verdict.json`): **CR-1 FAIL, CR-2 EQUIVALENT (at the floor), CR-3 FAIL**
| arm | params | final train loss | ORIG step_all | TEST step_op | TEST step_ptr | TEST step_all |
|---|---|---|---|---|---|---|
| S3-Ctrl 2026 / 2027 | 1,154,181 | 2.89 (chassis) | 0.454 / 0.455 | 0.523 / 0.519 | 0.242 / 0.251 | 0.192 / 0.201 |
| S3-PBT 2026 / 2027 | 1,719,299 | 4.39 / 4.29 | 0.050 / 0.053 | 0.318 / 0.325 | 0.086 / 0.078 | 0.032 / 0.031 |
| S3-PBTD 2026 (dense + context bus) | 1,719,299 | 4.25 | 0.056 | 0.331 | 0.085 | 0.033 |
| S3-PBTR 2026 / 2027 (canonical) | 59,651 | 7.88 / 7.68 | 0.012 / 0.014 | 0.343 / 0.340 | 0.030 / 0.032 | 0.015 / 0.015 |
- **CR-1 FAIL:** PBTD − PBT = +0.001 step_all, +0.010 step_op (bars +0.050). Prediction PASS: **miss. The starvation diagnosis is wrong
  (or not the binding constraint):** giving the breath the sentences changed nothing.
- **CR-2 EQUIVALENT by the bar** (−0.018; band ±0.020). Prediction HURTS: miss on the letter. **Honest read: a floor effect** — both arms
  are near zero, so the bar cannot see a cost; the training losses (7.7–7.9 vs 4.25) say the reflection form fits far worse.
- **CR-3 FAIL** (−0.182). Prediction FAIL: right.
- **READ:** the pure skeleton has a ceiling of its own, independent of context and of dense-vs-reflection maps. Named suspects: (1) bus
  CROSSTALK (every read is through superposition, unit-norm contents); (2) the REPLACED STATE (no accumulation across breaths);
  (3) unit-circle projection discarding magnitude. Next: a zero-GPU autopsy on the banked checkpoints before any new form.

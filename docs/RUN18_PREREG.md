# Wave V2.3 Run 18 — Pre-Registration

**Pinned:** 2026-12-07, before any Run 18 code or measurement. **Authors:** Claude (audit & design) · Bryce (the word) · Gemini (census, draft & implementation).
**Base:** Run 17A (`9258bc5c`, `97.73%` ID, 5/5 Section 4 bars, `ECE = 0.0388`, `Cov@99% = 98.70%`, `AURC = 0.00066`, **1/5 guard FAIL: `OOD 3×3 = 98.00% < 98.5%`**).
**Rule:** all bars and guards are read at **final step 12,000 only**. Peaks don't count. Bars do not bend after the read.

---

## 0. Architectural Honesty & Exact Parameter Census (Required Disclosure)

In Run 17A, the 5-way router sealed `g_wave` to `0.0000` on `mod_add`, `linear_eq`, and `mul`, and `0.0058` on `mod_affine`. None of the three resonant tree modules reads the 24-beat Wave Core's state (`DiscreteCarryALU.step()` accepts `z` as an unused argument; `PrimeClockTree` and `InverseLinearTree` read only `x_global`). Exact per-component parameter breakdown of `WaveV23Solver` (`429,262` total):

| Component | Parameters | Share | Role in Run 17A |
|---|---:|---:|---|
| **24-Beat Wave Core + flat readout head** (MZI, Strang, Kerr, CB, Notebook) | **367,504** | **85.61%** | Feeds `CalibratedExitGate` only (`g_wave ≈ 0.000` on answers) |
| **SpectralEntryPrism** (incl. `op_embed`) | 28,774 | 6.70% | Encodes `x_global`/`x_premises` + `op_embed` for router |
| **CalibratedExitGate** | 2,723 | 0.63% | Predicts `c_exit` from Wave Core + trees' `p_dig` certainty features |
| **Resonant Trees Total (answering subsystem)** | **30,261** | **7.05%** | Produces ~100% of routed answers |
| &nbsp;&nbsp;↳ `DiscreteCarryALU` (`mul`) | 5,633 | 1.31% | `5,105` tree + `528` router |
| &nbsp;&nbsp;↳ `PrimeClockTree` (`mod_add`, `mod_affine`) | 24,072 | 5.61% | `23,528` tree + `544` router |
| &nbsp;&nbsp;↳ `InverseLinearTree` (`linear_eq`) | 556 | 0.13% | `28` tree + `528` router |
| &nbsp;&nbsp;↳ *Pure answering tree weights / 5-way router MLPs* | *28,661 / 1,600* | *6.68% / 0.37%* | Zero MLPs in answering trees; 1,600 params in bias-free router |

**Implication for framing:** Every write-up of Runs 16–18 must disclose that the answering subsystem is **`28,661` zero-MLP algebraic wave parameters** (`7.05%` with router) routed over learned `op_embed`, NOT the 367k continuous 24-beat Wave Core — and Run 18 registers a **zero-GPU Wave-Core cutoff test** on saved weights to measure directly whether `ECE`/`AURC`/`Cov@99%` come from the trees' `p_dig` or from the 367k Wave Core.

---

## 1. The Single Isolated Intervention (I4 — Symmetric 4-Tree `tree_aux_loss`)

In Runs 16A/16T/17A, `tree_aux_loss` supervised `mod_add`, `mod_affine`, and `linear_eq` digits directly, but omitted `mul`'s `carry_digit_logits` (only carries had `carry_aux_wt`). Under Run 17A's probability-space mixture (`log Σ g_k p_k`), `mul` took ~2,500 steps to wake up (`OOD 3×3 = 0.9%`, `2×2 = 17.8%` at Step 1,500 vs `71.1% / 88.0%` in 16A) and finished at `OOD 3×3 = 98.00%` (`98.5%` at 10.5k → `98.0%` at 12k).

**Intervention I4:** Add `carry_digit_logits` (`op_label == TASK_MUL`) to `tree_aux_loss` in `mycelium/wave/solver.py` using the exact same masked digit-CE formula normalized by masked row count:
- `m_mul = (op_label == TASK_MUL).cast(dtypes.float32)`
- `nll_mul_d = -(carry_digit_logits.log_softmax(axis=-1) * y_dig_oh).sum(axis=-1).mean(axis=-1)`
- `tree_aux_loss = tree_aux_loss + (nll_mul_d * m_mul).sum() / (m_mul.sum() + 1e-6)`

**Contract:**
- **Zero gradient into `op_embed` or the 5-way router** (`carry_digit_logits` reads only `x_rel` and `DiscreteCarryALU` weights — verified by unit check before GPU fire).
- **Zero extra parameters** (exact `429,262` params).
- **Zero other changes** vs. Run 17A (`--tree-aux-wt 0.25`, `--carry-aux-wt 0.25`, `--valve-sparse-wt 0.001`, `--muon-lr 0.0075`, `--grad-clip 1.0`, `--physics-lr-mult 2.0`, `log Σ g_k p_k`).
- **Stated ID ceiling expectation:** With `mod_affine` at `~88%` and the other 3 tasks at `100%`, maximum possible ID exact match is **`97.77%`** (`17A` achieved `97.73%`). **Run 18 is NOT expected to raise ID above `~97.7%`**; a flat ID around `97.5%–97.8%` is expected, not a failure.

---

## 2. New Instrumentation & Registered Zero-GPU Cutoff Test

Run 18 adds three non-training instrumentation hooks to `scripts/run_wave_day1_falsification.py`:
1. **Save final checkpoint weights** (`--save-ckpt results/wave_day1_falsification_run18a.safetensors`).
2. **Save per-item predictions** (`val_id`, `mul_3x2_ood`, `mul_3x3_ood` — predicted/true digits, sign, `c_exit`, `op_label`, exact-match bit) for reproducible slot-level audits.
3. **Zero-GPU Cutoff Test** (run immediately on the saved `18A` checkpoint after Step 12,000, zero weight updates):
   - **Cutoff A (Pure Trees — force `g_wave = 0`, re-normalize `[g_mul, g_add, g_aff, g_lin]`):** re-read ID exact, OOD `3×2`, OOD `3×3`, `ECE`, `AURC`, `Cov@99%`.
   - **Cutoff B (Core Severed — force `g_wave = 0` AND zero out `tier7_anchor`, `notebook`, `nb_c` entering `CalibratedExitGate`, leaving ONLY `cert_feat` from the trees' `p_dig`):** re-read `ECE`, `AURC`, and `Cov@99%` to measure the 367k Wave Core's exact contribution to calibration.

---

## 3. Arms & Sequence (Hold for Bryce's Word Before Each Subsequent GPU Fire)

| Step | What | Cost | Gate to continue |
|---|---|---|---|
| **18A** | Run 17A + I4 (`--seed 2026`, save ckpt + per-item preds + cutoff test) | ~33 min | Must pass all 5 Section 4 bars + all 5 guards at step 12k |
| **18T** | Init/dropout twin of 18A (`--seed 2026 --init-seed 2027`, save ckpt + cutoff) | ~33 min | Fires only if 18A passes 5/5 bars + 5/5 guards (hold for word) |
| **Base** | Fresh `~429k` Matched Transformer Baseline (`JIT=2`, `d=88, ff=248`, `0.13%` diff) | ~33 min | Fires only after twinned 5/5 PASS (`18A` + `18T`, hold for word) |

**"Twinned 5/5 PASS" is claimed only when BOTH `18A` and `18T` pass all 5 Section 4 bars AND all 5 regression guards.**

---

## 4. Pinned Bars, Guards & Mechanism Falsification Rules (Final Step 12,000 Only)

**Section 4 Bars (all 5 required):**
1. `ID exact > 95.0%`
2. `OOD 3×3 ≥ baseline − 2%`
3. `Val Refusal ECE < 0.05`
4. `Cov@99% precision > 0`
5. `g0/g5 ≥ 0.01`

**Regression Guards (all 5 required; any breach = arm FAILS regardless of ID):**
- `mul ID ≥ 99.5%`
- `OOD 3×2 ≥ 98.5%`
- `OOD 3×3 ≥ 98.5%`
- `mod_add ≥ 99.5%`
- `ECE < 0.05`

**Mechanism Read (Tests the Warmup Story Directly — Not Assumed):**
- **Step 1,500 check:** `OOD 3×3 ≥ 60.0%` **AND** `mul 2×2 ≥ 80.0%` (vs. 17A's `0.9% / 17.8%` and 16A's `71.1% / 88.0%`).
- **Kill / falsification rule for the warmup story:** If `18A` hits both Step-1,500 warmup targets (`≥ 60% / ≥ 80%`) **yet still finishes below `98.5%` on `OOD 3×3` at Step 12,000**, then the warmup story is **falsified / dead** — inspect the saved per-item `3×3` misses before any Run 19.
- **ID expectation:** `97.3%–97.8%` (bounded by the `~88%` `mod_affine` ceiling; zero late-run decay `ID(12k) ≥ ID(9k) − 0.5%`).

---

## 5. Disclosures Carried Forward

- `18T` is an init/dropout twin (same split `seed=2026` and batch order).
- Answering subsystem is `28,661` zero-MLP algebraic wave params (+ `1,600` router params + `op_embed`) carrying strong per-task algebraic priors; the `367,504`-param 24-beat Wave Core does not answer (`g_wave ≈ 0`) and its calibration contribution is measured directly by Cutoff B.
- Unseen-modulus generalization remains structurally excluded (per-$P$ tables; only `{11, 13, 17, 19, 23}` train).

---

## 6. Verdict & Cutoff A/B Readout (Appended 2026-12-07, After the Read; §0–§5 Untouched)

- **18A (`e5477d53`, `--seed 2026`, final step 12,000):** **5/5 Section 4 bars PASSED + 5/5 regression guards PASSED (UNTWINNED — awaiting `18T` + fresh `429k` Baseline).**
- **Headline numbers (step 12,000):**
  - **ID Exact Match:** **`97.84%`** (`5,264 / 5,380` — +2.84 pts / >9.5 SE above `95.0%` bar, right at the `~88.4%` `mod_affine` ceiling!).
    - `mod_add = 100.0%` (`1,000/1,000`), `linear_eq = 100.0%` (`1,000/1,000`), `mul = 100.0%` (`2,380/2,380`), `mod_affine = 88.4%` (`884/1,000`).
  - **OOD:** `OOD 3×2 = 99.50%` (PASS), **`OOD 3×3 = 99.60%`** (PASS — all-time record!).
  - **Calibration & Refusal:** **`ECE = 0.0368`** (PASS), **`Cov@99% = 98.81%`** at `99.00%` prec (PASS), **`AURC = 0.00116`** (145.8× lower risk than Baseline `0.16910`), `g0/g5 = 8.72` (PASS).
  - **All 5/5 regression guards PASS:** `mul ID = 100.0% ≥ 99.5%`, `OOD 3×2 = 99.5% ≥ 98.5%`, `OOD 3×3 = 99.6% ≥ 98.5%`, `mod_add = 100.0% ≥ 99.5%`, `ECE = 0.0368 < 0.05`.
  - **Warmup mechanism read (Step 1,500) — BOTH HIT:** `OOD 3×3 = 75.4%` (target `≥ 60.0%`; vs 17A `0.9%`) and `mul 2×2 = 90.4%` (target `≥ 80.0%`; vs 17A `17.8%`). Zero late-run decay (`97.3%` @ 9k → `97.8%` @ 10.5k → `97.84%` @ 12k).
  - **Routes & un-gated accuracy:** `gate_by_task = {mod_add: 1.0000, mod_affine: 0.9935, linear_eq: 1.0000, mul: 1.0000}`; `tree_own_acc = {mod_add: 1.0, mod_affine: 0.884, linear_eq: 1.0, mul: 1.0}` (zero routing gap!).
- **Registered Zero-GPU Cutoff Test (on saved `results/wave_day1_falsification_run18a.safetensors`):**
  - **Cutoff A (`g_wave = 0`, re-normalized tree routes):** `ID = 97.84%`, `OOD 3×2 = 99.50%`, `OOD 3×3 = 99.60%`, `ECE = 0.0368`, `AURC = 0.00115`, `Cov@99% = 98.81%` (identical to full model).
  - **Cutoff B (`g_wave = 0` AND 367k Wave Core severed from `CalibratedExitGate`):** `ID = 97.84%`, `OOD 3×2 = 99.50%`, `OOD 3×3 = 99.60%`, **`ECE = 0.0318`**, `AURC = 0.00244`, `Cov@99% = 88.88%`.
  - **Interpretation:** (1) The 367k 24-beat Wave Core contributes **0.00%** to answer accuracy — 100% of answers come from the `28,661`-param hand-built structured trees + `1,600`-param router + `op_embed`. (2) Even with the 367k Wave Core completely severed, the trees' `p_dig` certainty features alone clear every Section 4 bar (`ECE = 0.0318`, `Cov@99% = 88.88%`). (3) The 367k Wave Core *does* earn a measurable secondary ranking signal inside `CalibratedExitGate` on `mod_affine` misses (`AURC`: `0.00244 → 0.00115`, `Cov@99%`: `88.88% → 98.81%`).
- **Artifacts saved locally:** `results/wave_day1_falsification_run18a.safetensors`, `results/wave_day1_falsification_run18a_preds.npz`, `results/wave_day1_falsification_run18a.json`.
- **18T (`e5477d53`, init/dropout twin `--seed 2026 --init-seed 2027`, final step 12,000):** **5/5 Section 4 bars PASSED + 5/5 regression guards PASSED!**
  - **ID Exact Match:** **`97.30%`** (`5,235 / 5,380`, +7.7 SE above `95.0%`; `mod_add 100.0%`, `linear_eq 100.0%`, `mul 100.0%`, `mod_affine 85.5%`).
  - **OOD:** `OOD 3×2 = 99.50%` (PASS), `OOD 3×3 = 98.90%` (PASS), `carry_acc(2×2 / 3×3) = 1.000 / 1.000`.
  - **Calibration & Refusal:** `ECE = 0.0416` (PASS), `Cov@99% = 98.27%` at `99.02%` prec (PASS), `AURC = 0.00072`, `g0/g5 = 2.50` (PASS).
  - **Step-1,500 Warmup — BOTH HIT:** `OOD 3×3 = 68.9% ≥ 60%`, `mul 2×2 = 88.3% ≥ 80%`.
  - **Routes & un-gated accuracy:** `gate_by_task = {mod_add: 1.0000, mod_affine: 0.9941, linear_eq: 1.0000, mul: 1.0000}`; `tree_own_acc = {mod_add: 1.0, mod_affine: 0.856, linear_eq: 1.0, mul: 1.0}`.
  - **Zero-GPU Cutoff Test (`run18t.safetensors`):**
    - Cutoff A (`g_wave = 0`): `ID = 97.32%`, `OOD 3×3 = 98.90%`, `ECE = 0.0414`, `AURC = 0.00072`, `Cov@99% = 98.29%`.
    - Cutoff B (`core = 0`): `ID = 97.32%`, `OOD 3×3 = 98.90%`, **`ECE = 0.0194`**, `AURC = 0.00339`, `Cov@99% = 79.55%` (reproducing 18A: 367k core contributes `0.00%` to answers and `+18.74 pt` `Cov@99%` / `4.7×` `AURC` ranking lift on `mod_affine` misses).
- **Fresh `429k` Matched Transformer Baseline (`JIT=2`, `d_model=88, d_ff=248`, `428,721` params, `0.13%` diff vs Wave `429,262`, identical `seed=2026` & `carry_aux=0.25`, `results/wave_day1_falsification_run18.json`):**
  - **ID Exact Match:** `58.72%` (`mod_add 13.0%`, `mod_affine 22.7%`, `linear_eq 70.5%`, `mul 2×2 77.17%`, `3×1 / 1×3 99.0% / 99.0%`).
  - **OOD:** **`OOD 3×2 = 0.00%`**, **`OOD 3×3 = 0.00%`** (`carry>0` col acc `15.92%` vs Wave `99.88%`).
  - **Calibration & Refusal:** `ECE = 0.3443` (9.4× worse than Wave 18A), `AURC = 0.1370` (118×–190× higher risk), `Cov@99% = 24.18%` (`99.08%` prec), `g0/g5 = 20.79`.
- **WAVE V2.3 CLOSED VERDICT:** **OFFICIAL TWINNED 5/5 SECTION 4 PASS + 5/5 REGRESSION GUARDS** (with exact `0.13%`-parity Baseline and two-seed Cutoff A/B audit). Wave V2.3 is now frozen cleanly as the benchmark ledger: *learned routing over hand-built zero-MLP structured wave trees (`28,661` answering params + `1,600` router) beats a `428,721`-param generic Looped Transformer by `+38.6–39.1 pts` ID and `+98.9–99.6 pts` OOD `3×3`*. Next chapter: **Wave V3 Step 1** (shared wave-in/wave-out value interface + snap-per-hop cleanup).

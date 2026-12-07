# Wave V2.3 Run 17 — Pre-Registration

**Pinned:** 2026-12-06, before any Run 17 code or measurement. **Authors:** Bryce (the word) · Gemini (draft & implementation) · Claude (Run 16 mixture-scale hypothesis & audit).
**Base:** Run 16A (`95.45%` ID, 5/5 untwinned) & Run 16T (`93.35%` ID, 4/5 — twin FAIL on ID), commit `17ceaf28` (`429,262` params).
**Rule:** all bars below are read at **final step 12,000 only**. Peaks don't count. Bars do not bend after the read.

---

## 0. What Run 16A + 16T Established (Two-Seed Autopsy)

Across two independent init/dropout seeds (`16A`: `seed=2026`, `16T`: `--init-seed 2027`, identical split & batch schedule):
- Un-gated tree accuracy is **`97.70%` (`16A`) / `97.21%` (`16T`)** — with `mod_add`, `linear_eq`, and `mul` all **`100.0%` exact** (`4,380 / 4,380`) on BOTH seeds and `mod_affine` at `87.6% / 85.0%`.
- Yet routed accuracy dropped **`-2.25 pts` (`16A`: `95.45%`)** and **`-3.86 pts` (`16T`: `93.35%`)**, decaying monotonically from Step 7.5k → 12k:
  - `linear_eq`: `100.0%` un-gated → `92.7%` (`16A`) / `90.3%` (`16T`) routed (`g_lin ≈ 0.920`, `g_wave ≈ 0.080`).
  - `mod_affine`: `87.6% / 85.0%` un-gated → `82.9% / 73.9%` routed (`g_aff ≈ 0.922`, `g_wave ≈ 0.073`).
- `d2..d5` are `100.0%` exact and `sign_acc` is `99.87% / 99.91%` on both seeds; **all routed drops sit on `d0` and `d1`**.
- **Root cause:** `mycelium/wave/solver.py` mixes **unbounded raw** `wave_digit_logits` with the trees' **bounded log-probabilities** (`Σ_k g_k l_k`). Late in training (7.5k → 12k), memorized flat-Wave logits grow large enough that `~0.08 × wave_logit` outvotes the softer `d0`/`d1` log-prob margins of `InverseLinearTree` (Laplace neighbor tail) and `mod_affine`.

---

## 1. The Single Isolated Intervention (I3 — Probability-Space Mixture)

Replace linear logit mixing (`Σ_k g_k l_k`) in `WaveV23Solver.forward()` (`mycelium/wave/solver.py`) with an exact **probability-space mixture** on both digits and sign:

$$\text{digit\_logits} = \log\Big(\sum_{k \in \{\text{wave, mul, add, aff, lin}\}} g_k \cdot \operatorname{softmax}(\ell_k) + 10^{-7}\Big)$$

$$\text{sign\_logits} = \log\Big((1 - g_{\text{lin}}) \cdot \operatorname{softmax}(\ell_{\text{wave\_sign}}) + g_{\text{lin}} \cdot \operatorname{softmax}(\ell_{\text{lin\_sign}}) + 10^{-7}\Big)$$

**Contract:**
- **Zero extra parameters** (exact `429,262` params, identical to 16A/16T).
- **Zero other hyperparameter changes:** same `--tree-aux-wt 0.25`, `--carry-aux-wt 0.25`, `--valve-sparse-wt 0.001`, `--carry-gate-bias -3.5`, `--muon-lr 0.0075`, `--grad-clip 1.0`, `--physics-lr-mult 2.0`, `conf_wt = 0.5`, same data split (`--seed 2026`).
- Because $p_{\text{wave}} \le 1.0$ is strictly bounded regardless of raw logit magnitude, `~8%` `g_wave` can no longer outvote a confident `~92%`-routed `100%`-exact tree.
- **Explicit calibration risk:** Switching to `log Σ_k g_k p_k` changes the `p_dig` certainty features fed into `CalibratedExitGate`. **`ECE < 0.05` is therefore pinned as an explicit guard**; `conf_wt` is NOT tuned inside Run 17.

---

## 2. Arms & Sequence (Hold for Bryce's Word Before Each Subsequent GPU Fire)

| Step | What | Cost | Gate to continue |
|---|---|---|---|
| **17A** | Run 16A + I3 (`--seed 2026`, identical split & batch order) | ~33 min | Must pass all 5 Section 4 bars + all 5 guards at step 12k |
| **17T** | Init/dropout twin of 17A (`--seed 2026 --init-seed 2027`) | ~33 min | Fires only if 17A passes 5/5 + guards (hold for word) |
| **Base** | Fresh `~429k` Matched Transformer Baseline (`JIT=2`, `d=88, ff=248`, `0.13%` diff) | ~33 min | Fires only after twinned 5/5 PASS (`17A` + `17T`, hold for word) |

**"5/5 PASS" is claimed only when BOTH `17A` and `17T` pass all 5 bars and all 5 guards.** (Note: `17T` varies model init and dropout stream while holding data split and minibatch order fixed — disclosed explicitly.)

---

## 3. Pinned Bars, Guards & Mechanism Predictions (Final Step 12,000 Only)

**Section 4 Bars (all 5 required):**
1. `ID exact > 95.0%`
2. `OOD 3×3 ≥ baseline − 2%`
3. **`Val Refusal ECE < 0.05`** *(also explicit calibration guard for I3)*
4. `Cov@99% precision > 0`
5. `g0/g5 ≥ 0.01`

**Regression Guards (any breach = arm FAILS regardless of ID):**
- `mul ID ≥ 99.5%`
- `OOD 3×2 ≥ 98.5%`
- `OOD 3×3 ≥ 98.5%`
- `mod_add ≥ 99.5%`
- `ECE < 0.05`

**Mechanism Predictions (`17A` & `17T`):**
| Read | Prediction |
|---|---|
| `linear_eq` routed | `≥ 98.0%` *(up from `92.7% / 90.3%`, matching `100%` tree-own)* |
| `mod_affine` routed | `≥ 84.0%` *(up from `82.9% / 73.9%`, tracking `~85–88%` tree-own)* |
| **ID exact (step 12k)** | **`≥ 96.8%`** *(≥ 6 SE above `95.0%` bar for robust twin margin)* |
| Late-run decay (`12k` vs `9k`) | `ID(12k) ≥ ID(9k) − 0.5%` *(no `7.5k → 12k` raw-logit drag)* |
| `gate_by_task` (`g_lin`, `g_aff`) | `≥ 0.85` |

**Kill / Diagnosis Rules:**
1. `tree_own_acc ≥ 97%` **but** `ID < 95.0%` → check `gate_by_task`: if `g_lin` or `g_aff < 0.6`, bounded probability-mixture gradients weakened router opening against `wave_floor = +3.5`.
2. `ID ≥ 96.5%` **but** `ECE ≥ 0.05` → `p_dig` probability-mixture sharpness shifted `c_exit` calibration; report honestly as a FAIL on the ECE guard (do not bend `conf_wt` inside Run 17).
3. Any regression guard breached → arm fails; autopsy before Run 18.

---

## 4. Disclosures Carried Forward

- `17T` is an init/dropout twin (same split `seed=2026` and batch order).
- The three resonant trees carry strong per-task algebraic priors (`DiscreteCarryALU`, `PrimeClockTree`, `InverseLinearTree` with `[-50..+50]` slots sized to `x in [-49, 49]`); the win over the matched Transformer is a win for differentiable zero-MLP algebraic wave primitives + learned routing over flat attention/FFNs.
- Unseen-modulus generalization stays structurally excluded (per-$P$ tables; only `{11, 13, 17, 19, 23}` train).

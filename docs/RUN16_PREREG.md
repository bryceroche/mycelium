# Wave V2.3 Run 16 — Pre-Registration

**Pinned:** 2026-12-04, before any Run 16 code or measurement. **Authors:** Claude (draft) · Bryce (the word) · Gemini (implementation).
**Base:** Run 15 (`e3fec6f3`), single seed, final step 12k.
**Rule:** the bars below are read at **final step 12,000 only**. Peaks don't count. They don't bend after the read.

---

## 0. What Run 15 established (the diagnosis)

`gate_by_task` for linear_eq at 12k was `[g_wave .733, g_mul .009, g_add .097, g_aff .062, g_lin .098]`. The InverseLinearTree scored
99.1% standalone but gets 9.8% of the route, so the flat core carries the task (72.7%). This is the **mandatory-road law**:
the tree enters through a gain (g_lin ≈ 0.03 at init), so its gradient is scaled by its own route weight. Its early outputs are blurry,
so the router learns to prefer the core and the tree starves. Mul escaped because `carry_aux_wt` gives the
DiscreteCarryALU a direct, ungated gradient road. The other trees have none.

**Arithmetic of the 95% bar** (val counts add 1000 / aff 1000 / lin 1000 / mul 2380 = 5380): with add 100%, mul 100%,
lin 99%, the bar needs **mod_aff ≥ 74.1%**. linear_eq is the lever, and mod_affine only has to hold.

---

## 1. The two interventions

### I1 — Per-tree task-masked aux loss (`--tree-aux-wt`, registered value 0.25 = `carry_aux_wt`)
For each resonant tree, apply CE on **the tree's own un-gated output**, masked to its task's rows and normalized by the masked row count:
- PrimeClockTree add branch: digit CE on `mod_add_logits`, rows `op_label == TASK_MOD_ADD`.
- PrimeClockTree affine branch: digit CE on `mod_aff_logits`, rows `op_label == TASK_MOD_AFFINE`.
- InverseLinearTree: digit CE on `lin_digit_logits` + 0.25 × sign CE on `lin_sign_logits`, rows `op_label == TASK_LINEAR_EQ`.

Contract: the trees read only `x_global`, so this loss puts **no gradient into `op_embed` or the router**. The router still
learns only from the mixture loss and does so **after** the tree has become sharp. That is the "two-terminal" form: the organ gets
its own road, and routing stays earned. **No router supervision on `op_label`** (that would be hard routing and is out of scope).
It is not a Goodhart-fence issue either: the target is the gold answer, not a monitored diagnostic.

### I2 — Harmonic-power form for mod_affine (replaces `u/v/ab_shared/ab_clk_*`)
The current branch learns `a·b` through shared linear maps, so it is a fit, not a phase, and caps at 88.3% standalone. The native form:
- `z_a = psi_1(a | P)`: the **existing** shared additive encoder at harmonic 1 (the same waves the add branch trains to 99.9%).
- `w = z_a^b · psi_1(c | P)`: raise `a`'s wave to the integer power `b` by **repeated complex multiplication** (the dial turned `b`
  times; powers `z^0..z^28` by cumulative product, selected by `b`'s one-hot built from `(b0, b1)` exactly as `mp` is built from `m`).
- Harmonics for unbinding: `w^h`, h = 1..8, again by repeated multiplication. Unbind with the existing `harm_w` + clock face.

**Guardrail check:** no multiplication table and no `h·b mod P` lookup. The only integers are the input's own `b` used as an exponent.
The new form adds **zero parameters** and deletes the affine branch's ~20k (the wave side gets smaller, which is conservative for parity).

**Known risks (the PoC measures them):**
- (a) Phase error in `z_a` is amplified up to `b·h ≤ 22·8 = 176×`.
- (b) The loss is highly oscillatory in `z_a`'s phase (dead end #6: cosine local minima). The mitigation is built in: the add branch anchors
  `psi_1` from step 0.

---

## 2. Sequence & arms (hold for the word before each GPU fire)

| Step | What | Cost | Gate to continue |
|---|---|---|---|
| P0 | I2 standalone PoC: mod_affine only, same splits, same budget as the 88.3% PoC (6k steps) | seconds–minutes | **≥ 95%** held-out → integrate. **< 88.3%** → the I2 form is dead (banked) and Run 16B is not fired |
| 16A | Run 15 + I1 only | ~33 min | — (attribution arm; fires regardless of P0) |
| 16B | Run 15 + I1 + I2 | ~33 min | fires only if P0 passed |
| 16T | seed twin of the best passing arm (new init seed, **same data split** seed 2026) | ~33 min | fires only if 16A or 16B shows 5/5 |
| Base | fresh ~429k matched baseline (`JIT=2`) | ~33 min | after a twinned 5/5 |

16A exists so that the router fix and the new mod_affine form are attributed separately. Without it a 16B pass can't say which change did the work.

---

## 3. Bars (final step 12k; Section 4 unchanged)

**Section 4 (all five for PASS):** ID exact > 95% · OOD 3×3 ≥ baseline − 2% · ECE < 0.05 · coverage > 0 at ≥ 99% precision · g0/g5 ≥ 0.01.
**"5/5 PASS" is claimed only when the seed twin (16T) also passes all five.** A single-seed 5/5 is reported as "5/5, untwinned".

**Regression guards (any breach = arm FAILS regardless of ID):** mul ID ≥ 99.5% · OOD 3×2 ≥ 98.5% · OOD 3×3 ≥ 98.5% · mod_add ≥ 99.5%.

**Mechanism reads (attribution, both arms):**
| Read | 16A prediction | 16B prediction |
|---|---|---|
| `gate_by_task[lin][g_lin]` | ≥ 0.90 | ≥ 0.90 |
| tree's own accuracy, lin rows (un-gated) | ≥ 98% | ≥ 98% |
| linear_eq (routed) | ≥ 95% | ≥ 95% |
| tree's own accuracy, aff rows | 80–88% (toward standalone 88.3) | ≥ 95% |
| mod_affine (routed) | ≥ 74% | ≥ 92% |
| ID exact | ≥ 95% (plausible, not assured) | ≥ 97% |

**Kill / diagnosis rules (read in this order):**
1. Tree's own lin accuracy ≥ 98% **but** g_lin < 0.5 → starvation is fixed but the router doesn't open. The gate form itself is the
   problem (log-prob mixture, `valve_sparse` cost on `1 − g_wave`). Next form: route-level read, not a bigger aux weight.
2. Tree's own lin accuracy < 95% with aux on → the integrated input differs from the standalone PoC. Audit `x_global` slices
   (a0/b0..c2/sign bits) before any re-run.
3. ID gain arrives with an ECE breach → mixture-confidence drift. Report it; don't tune `conf_wt` inside this registration.
4. Any regression guard breached → the arm fails, and the guard metric gets a slot-level autopsy before Run 17.

---

## 4. Disclosures carried forward
- Single seed until 16T. Under THE NUMBER (CLAUDE.md §4), a difference under 2 points between arms is not a claim.
- Each tree carries a strong **per-task algebraic prior** (carry convolution, modular clock, `(c−b)·w(a)` with ±50 slots sized to x ∈ [−49, 49]).
  The win over the generic transformer is a win for structural priors. Every write-up states this.
- Unseen-modulus generalization stays structurally excluded (per-P learned waves; only {11,13,17,19,23} train). That is a separate future form.

---

## 5. Verdicts (appended 2026-12-04, after the reads; §0–§4 untouched)

- **P0 (I2 harmonic-power):** FAIL, banked. val_aff 7.7% at 6k (33.0% with ψ₁ detached + gauge-fixed) vs the 88.3% kill bar.
  Both registered risks showed up (phase-error amplification, oscillatory minima). 16B not fired, per §2.
- **16A (I1):** **5/5 Section 4 + 4/4 guards, UNTWINNED.** ID 95.45% (5,135/5,380). The margin over the bar is 0.45 pt (24 items);
  binomial SE at p≈0.95, n=5,380 is ≈0.30 pt, so the margin is ~1.5 SE. **The twin can honestly fail. The bar does not move if it does.**
- **Mechanism predictions:**
  - Hits: g_lin 0.921 (≥0.90), lin tree-own 100% (≥98%), aff tree-own 87.6% (80–88%), aff routed 82.9% (≥74%), ID ≥95%.
  - **MISS: linear_eq routed 92.7% vs ≥95% predicted**, even though the tree alone is 100% exact on all 1,000 items.
- **Open hypothesis for the miss (to be tested by autopsy, not assumed):** the router mixes **unnormalized** wave-core logits
  (`nb_feat @ digit_w + digit_b`) with the trees' **log-probabilities** (floored at log 1e-6 ≈ −13.8; upper digits d2..d5 use a
  fixed 0/−6 template, sign mixed the same way). A g_wave of ~0.08 times a large raw logit can outvote the tree's 0.92 × 6 margin on the
  upper digits or the sign. Prediction: the 73 routed-wrong lin items concentrate on d2..d5 and/or the sign, not on d0/d1.
  If confirmed, the next form is a true mixture, `log Σ_k g_k p_k`, registered as Run 17. It cannot rescue or alter 16A/16T.
- **16T (seed twin of 16A: `--seed 2026 --init-seed 2027`, appended 2026-12-06):** **FAIL on ID bar (4/5 Section 4 bars, 4/4 regression guards).**
  - Final step 12k: **ID `93.35%`** (`< 95.0%` → **FAIL**), `mod_add 100.0%`, `mod_affine 73.9%`, `linear_eq 90.3%`, `mul 100.0%`, `OOD 3×2 99.60%`, `OOD 3×3 99.00%`, `ECE 0.0483` (PASS), `Cov@99% 86.21%` at `99.01%` prec (PASS), `AURC 0.0184`, `g0/g5 4.80` (PASS).
  - Un-gated `tree_own_acc`: `mod_add 100.0%`, `linear_eq 100.0%`, `mul 100.0%`, `mod_affine 85.0%` (**`97.21%` overall** vs `97.70%` on 16A); routes: `g_add 0.8738`, `g_aff 0.9178`, `g_lin 0.9193`, `g_mul 1.0000` (`g_wave` `0.126 / 0.076 / 0.081 / 0.000`).
  - **Run 16 closed verdict:** Twinned 5/5 PASS is **NOT claimed**; fresh 429k Baseline is held until a twinned 5/5 arm passes (per §2).
  - **Autopsy update on the mixture-scale hypothesis:** The specific sub-prediction (`d2..d5` / `sign`) is **falsified** — on BOTH 16A and 16T, `d2..d5 = 100.0%` and `sign = 99.87% / 99.91%`. All routed drops (`-7.3 / -9.7 pts` on `linear_eq`, `-4.7 / -11.1 pts` on `mod_affine`) sit on **`d0` and `d1`**, worsening steadily from step 7.5k → 12k as raw unbounded `wave_digit_logits` grow on memorized train rows and overpower the softer `d0`/`d1` log-prob margins of `InverseLinearTree` and `mod_affine` (whereas `mod_add`'s 8-harmonic peak keeps a wider margin). This cleanly motivates **Run 17** (`log Σ_k g_k p_k` probability-space mixture, with `ECE < 0.05` registered as an explicit guard).

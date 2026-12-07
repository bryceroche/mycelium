# Mycelium Wave V2.3 — New-Model Onboarding & Progress Brief

**Last Updated:** 2026-12-05  
**Active Branch:** `wave-v2` (synced to `main`; V1 Factor-Graph / MATH-500 ledger preserved intact on `main`)  
**Collaborators:**
- **Bryce Roche** — Architect & physical intuitions (*jet engine compression, internal map navigation, keys & message passing, local growth like neurons/roots/lightning/mycelium, thrumming resonant cavities, prime-geared clocks, wind-patterned sand on the beach, 2-Tree Concept × Transformation phase binding & conjugate unbinding*).
- **Gemini** — Co-architect, mathematical formalization, pure tinygrad R9700 implementation, diagnostics, and experimental iteration across **Wave V2.3 Runs 1–16A** (`mycelium/wave/`).
- **Claude** — Co-architect of V1 Factor-Graph / MATH-500 (`main` branch, `CLAUDE.md`, `mycelium/csp_core.py`), the continuous↔discrete Mirror Components specification (`CLAUDE.md §9`), and Run 16 pre-registration & scientific audit (`docs/RUN16_PREREG.md`).

> **Purpose of this document:** Bring any newly instantiated model up to full speed in ~2 minutes — core physics thesis, exact codebase map, hard-won R9700/tinygrad invariants, complete Run 1–16A trajectory, falsified dead ends not to repeat, and exact next frontiers.

---

## 1. The One-Paragraph Thesis

Standard MLPs and flat Transformers memorize arithmetic like recording the GPS coordinates of every grain of sand on a beach (an SQL cross-join). The instant operand width grows (`2×2` training → unseen `3×3` multiplication), they collapse to **0.00%**. **Mycelium Wave V2.3** replaces flat memorization with **differentiable complex wave physics** ($\mathbf{F} = \mathbf{E} + i c \mathbf{B}$), **Concept × Transformation phase binding** ($\phi = \psi \cdot T$), **conjugate unbinding** ($\operatorname{Re}(\phi \cdot \overline{\text{basis}})$), **universal Fourier clock faces with 100% learned operand waves**, and **local-growth operator-resonance routing** — all implemented from scratch in pure **tinygrad** on a single desktop AMD R9700 GPU with **zero ROCm, zero CUDA, zero PyTorch, and zero hardcoded arithmetic tables**.

**Headline Proof (Section 4 Brittle-Arithmetic Falsification, 12,000 steps, ~420k params, single seed — final step-12k metrics only):**
- **Matched 24-Step Looped Transformer Baseline (`417,713` params):** `53.22%` ID exact match, `8.2%` `(a+b) mod m`, `17.7%` `(a*b+c) mod m`, `63.2%` `a*x+b=c`, `66.6%` `2×2` mul, **`0.00%` OOD `3×2`**, **`0.00%` OOD `3×3`**, `ECE = 0.2045`, `AURC = 0.1691`, `Cov@99% = 19.41%`.
- **Wave V2.3 Run 14 (`428,706` params):** **`90.24%` ID exact match**, **`100.00%`** `(a+b) mod m`, **`69.00%`** `(a*b+c) mod m`, **`78.50%`** `a*x+b=c`, **`100.00%`** `mul` ID (`2,380/2,380`), **`99.60%` OOD `3×2`**, **`99.30%` OOD `3×3`**, **`ECE = 0.0339` (6× better)**, **`AURC = 0.0200` (8.5× lower risk)**, **`Cov@99% = 52.32%`** (**4/5 Section 4 bars**).
- **Wave V2.3 Run 15 (`429,262` params):** `88.31%` ID exact match (`99.9%` `mod_add`, `64.5%` `mod_affine`, `72.7%` `linear_eq`, `100.0%` `mul`, `99.5%` OOD `3×2`, `99.3%` OOD `3×3`, `ECE = 0.0513`). **Key diagnostic finding:** `gate_by_task['linear_eq'] = [0.733, 0.009, 0.097, 0.062, 0.098]` — confirming **mandatory-road starvation** (`InverseLinearTree` hit `99.1%` standalone, but starved at `g_lin = 9.8%` inside the full model because the flat Wave core out-voted it early).
- **Wave V2.3 Run 16A (`429,262` params — I1 per-tree aux road `--tree-aux-wt 0.25`, `seed=2026`):** **`95.45%` ID exact match** (`99.9%` `mod_add`, `82.9%` `mod_affine`, `92.7%` `linear_eq`, `100.0%` `mul`), **`99.60%` OOD `3×2`**, **`99.30%` OOD `3×3`**, **`ECE = 0.0439`**, **`AURC = 0.00739`**, **`Cov@99% = 92.36%`**, **`g0/g5 = 6.00`** — **5/5 Section 4 bars PASS (untwinned)** + **4/4 guards PASS** (`tree_own_acc`: `add=100%`, `lin=100%`, `mul=100%`, `aff=87.6%` → `97.70%` un-gated).
- **Wave V2.3 Run 18A (`429,262` total params = `28,661` answering tree params + `1,600` router + `28,774` prism + `367,504` Wave Core + `2,723` exit gate — I4 symmetric 4-tree aux + I3 prob-mix, `seed=2026`, untwinned):** **`97.84%` ID exact match** (`100.0%` `mod_add`, `88.4%` `mod_affine`, `100.0%` `linear_eq`, `100.0%` `mul`), **`99.50%` OOD `3×2`**, **`99.60%` OOD `3×3`**, **`ECE = 0.0368`**, **`Cov@99% = 98.81%`**, **`AURC = 0.00116` (146× lower risk than Baseline)**, **`g0/g5 = 8.72`** — **ALL 5/5 Section 4 bars + ALL 5/5 regression guards PASS (untwinned)**! Step-1,500 warmup test HIT (`OOD 3×3 = 75.4%`, `2×2 = 90.4%`). **Cutoff B (367k Wave Core severed):** `ID = 97.84%`, `OOD 3×3 = 99.60%`, `ECE = 0.0318`, `AURC = 0.00244`, `Cov@99% = 88.88%` — proving 100% of answers come from the `28,661`-param hand-built structured trees + router, while the 367k core adds a `+9.93 pt` `Cov@99%` / `2.1×` `AURC` ranking gain on `mod_affine` misses ([`docs/RUN18_PREREG.md`](RUN18_PREREG.md) §6). *(Awaiting `18T` twin + fresh `429k` Baseline before claiming twinned 5/5 PASS.)*

> **Honest Scope & Scientific Framing (read before citing):** The three resonant trees (`DiscreteCarryALU`, `PrimeClockTree`, `InverseLinearTree`) embed **strong per-task algebraic/structural priors** (shift-equivariant carry recursion, modular Fourier clocks, and affine inversion $(c-b)\cdot w(a)$ over $\{-50 \dots +50\}$ matching the dataset's $x \in [-49, 49]$ range), while learning 100% of their operand encodings, bindings, scales, reciprocals, and routing from scratch with zero MLPs and zero hardcoded tables. The win over the generic Looped Transformer is real, and should be read honestly as a win for **differentiable zero-MLP algebraic wave primitives + learned routing** over flat attention/FFNs — not as generic prior-free wave physics. All runs to date are single-seed (`seed=2026`); landmark claims require a second seed (twin check).

---

## 2. Non-Negotiable Principles & Guardrails

1. **Zero Hardcoded Arithmetic Tables or Dataset-Specific Shortcuts:**
   - Never hardcode multiplication tables, base-10 place values (`1, 10, 100`), reciprocals (`1/a`), or dataset-specific prime lists.
   - **What IS allowed:** Anchoring universal mathematical coordinate frames (the universal DFT clock face $e^{i 2\pi m d / 10}$ for base-10, $e^{i 2\pi h r / P}$ for all integer moduli $P \in \{2 \dots 29\}$, and integer slot centers $k \in \{-50 \dots +50\}$). **100% of operand embeddings, leaf bindings, phase transitions, place scales, reciprocals, and routing must be learned purely by gradient descent.**
2. **Breath-Invariant, Bias-Free Operator-Resonance Routing ("Local Growth"):**
   - Specialized resonant trees grow open *only* where local operator resonance (`op_embed`) justifies them, competing against a fixed closed floor (`wave_floor = +3.5`, corresponding to `carry_gate_bias = -3.5`) under light metabolic sparsity (`valve_sparse_wt`).
   - **Never** add a shared global learnable bias `gate_b` (leaks across tasks) or per-breath `gate_loc_w` (zero-padded top digits `d4, d5` on `2×2` train the valve to slam shut on unseen `3×2`/`3×3` OOD answers).
3. **Phase-Preserving Optimization ("Thrumming Resonant Cavity"):**
   - `ComplexMuon` ($G G^H$ quintic Newton-Schulz) on 2D complex weights with **`--muon-lr 0.0075`** (above `0.0075`, 24-beat recurrent loops rattle and crater mid-run).
   - `ComplexCoupledAdamW` with shared $|g|^2$ second moment (zero phase shear `< 2.4e-7 rad`), phase-preserving global L2 gradient clipping (`--grad-clip 1.0`), `--physics-lr-mult 2.0`, and **strictly zero weight decay** on MZI angles (`thetas`, `phis`, `psi`) and circular phase waves.
4. **Branch Hygiene:**
   - Stay on `wave-v2` in `/home/bryce/mycelium`. Keep V1 MATH-500 (`main`) intact. When syncing `wave-v2` into `main`, use a temporary worktree and preserve `main`'s North Star banner (`docs/CORE_THEORIES.md`) at the top of `README.md`.

---

## 3. Hardware & Tinygrad Operational Invariants (AMD R9700 `gfx1201`)

| Rule | Exact Command / Practice | Why |
|---|---|---|
| **GPU device flag** | Always `DEV=PCI+AMD` | Bare `DEV=AMD` hits the Raphael iGPU (`gfx1036`), NOT the R9700 (`gfx1201`, PCI `03:00.0`). |
| **PCI capabilities** | `/home/bryce/src/tinygrad/extra/amdpci/setup_python_cap.sh` | Needed if `/usr/bin/python3.12` gets upgraded via `apt` and loses PCI `cap_sys_rawio/admin` caps. |
| **Separate OS processes** | Run `--model wave` and `--model baseline` in separate processes using `--wave-json` | Guarantees 100% clean GPU memory wipe between Wave and Baseline with exact param parity & merged report. |
| **Baseline `JIT=2`** | `JIT=2 DEV=PCI+AMD` for `--model baseline` | Bypasses tinygrad's `HCQGraph` PM4 batching bug (`MEMVIOL`) on `gfx1201` for non-power-of-two `d_model` (keeps full compiled kernel speed). |
| **Zero-gather CE** | One-hot broadcast `(target == arange)` | Avoids `Tensor.gather` memory faults inside `@TinyJit` on `gfx1201`. |
| **Eager probe sync** | `Device[Device.DEFAULT].synchronize()` after grad probes | Prevents race between eager gradient inspection and `@TinyJit` graph capture. |
| **Complex matmul fusion** | `.contiguous()` on `(re + im)` and Gauss intermediates `p1, p2` | Unlocks the theoretical `4/3 = 1.33×` Gauss 3-matmul speedup on `gfx1201`. |

---

## 4. Architecture & Codebase Map (`mycelium/wave/`)

Every Wave V2.3 component lives in pure tinygrad under [`mycelium/wave/`](../mycelium/wave/):

| File | Role | Key Mechanism & Contract |
|---|---|---|
| [`complex_tensor.py`](../mycelium/wave/complex_tensor.py) | Complex math core | `ComplexTensor(re, im)` (Riemann-Silberstein pair $\mathbf{F} = \mathbf{E} + i c \mathbf{B}$), `ComplexLinear`, Gauss 3-matmul (`1.33×` speedup). |
| [`unitary.py`](../mycelium/wave/unitary.py) | Conservative-dissipative dynamics | Radix-2 `ButterflyMZI` + diagonal phase $e^{i\psi}$ ($\|U^H U - I\|_F \approx 2\times 10^{-6}$), symmetric `StrangStep` ($U_{\text{half}} e^{-\sigma \Delta t} U_{\text{half}}$), soft AGC (`cap=6.0`), optical Kerr SPM, learned lead-lag $\Delta\phi_{RJ}$. |
| [`clock.py`](../mycelium/wave/clock.py) | Temporal geometry | `TemporalClock` (T6/T8) + exact unitary $60^\circ$/breath `t6_rotate_around_anchor` around Tier 7 anchor. |
| [`prism.py`](../mycelium/wave/prism.py) | Input encoding | 4-band `SpectralEntryPrism`, Matryoshka Band-0 coarse head, batch-invariant multi-positive `contrastive_operator_loss` on `op_embed`. |
| [`memory.py`](../mycelium/wave/memory.py) | Wave memory banks | Immutable `PremiseBank` (4 slots), repulsive-packed `CuttingBoard` (16 slots, `~34°` min phase gap), append-only `PerBreathNotebook` (6 breaths + confidence $c_k$). |
| [`exit_gate.py`](../mycelium/wave/exit_gate.py) | Self-certification | `CalibratedExitGate` fed with digit-certainty features (`max_p`, entropy, `min_max_p`, `mean_ent`) + `conf_dropout=0.25`; exact `compute_ece`, `compute_aurc`, `evaluate_refusal_gate`. |
| [`optim.py`](../mycelium/wave/optim.py) | Phase-preserving optimizers | `ComplexMuon` (`--muon-lr 0.0075`) + `ComplexCoupledAdamW` (shared $|g|^2$, global L2 `--grad-clip 1.0`, zero WD on MZI & wave phase params, per-param LR multipliers). |
| [`carry_alu.py`](../mycelium/wave/carry_alu.py) | **Task 3 Resonant Tree** (Base-10 Mul) | **Zero MLPs, zero hardcoded tables.** Bottom-up 2-level Concept × Transformation Tree: weight-tied leaf binding `c_u * t_v` over relative shift-equivariant digit window `(a[k-j], b[j])`, 5-harmonic $\mathbb{Z}_{10}$ DFT clock face, discrete carry-register phase binding, conjugate unbinding, and RBF carry quantization. Solved `mul` to **`100%` ID, `99.6%` OOD `3×2`, `99.3%` OOD `3×3`**. |
| [`prime_clock.py`](../mycelium/wave/prime_clock.py) | **Tasks 0 & 1 Resonant Tree** (Modular) | **Zero MLPs, zero hardcoded modular formulas (`23.5k` params).** Universal $\mathbb{Z}_P$ DFT clock face bank for all $P \in \{2 \dots 29\}$; learned unit-disk `(re, im)` operand waves for `(a, b, c)` + 2-level multiplicative + additive phase binding (`u(a)*v(b)` → `* psi(c)`). Solved `mod_add` to **`100.0%`** and lifted `mod_affine` from `16.1% → 76.9%` peak (`88.3%` standalone). |
| [`inverse_linear.py`](../mycelium/wave/inverse_linear.py) | **Task 2 Resonant Tree** (Linear Eq, Run 15) | **Zero MLPs, 28 learned physics params.** Factorized inverse affine group inversion $T_{a,b}^{-1}(c) = w_{\text{inv}}(a)\cdot(\alpha_c v(c) + \alpha_b v(b))$ with shared 10-digit vector `w_dig`, 3 learned place scales `p_scale`, 2 sign polarities `s_fac`, and Laplace quantization over 101 signed integer slots $\{-50 \dots +50\}$. Hit **`99.1%`** standalone on held-out `linear_eq` in 6.2s. |
| [`solver.py`](../mycelium/wave/solver.py) | Unified `WaveV23Solver` | Integrates 24-beat Wave Core + `DiscreteCarryALU` + `PrimeClockTree` + `InverseLinearTree` via a **5-way pure operator-resonance softmax router** `[g_wave, g_mul, g_add, g_aff, g_lin]` (`429,262` params). |
| [`baseline.py`](../mycelium/wave/baseline.py) | Control model | Matched-parameter 24-step `LoopedTransformerBaseline` (`match_baseline_dims`, `RealMuon + AdamW`, identical carry-aux supervision). |
| [`arith_data.py`](../mycelium/wave/arith_data.py) | Section 4 dataset | Little-endian 4-task generator (`train=34,720`, `val_id=5,380`, strictly disjoint `mul_3x2_ood=1,000` and `mul_3x3_ood=1,000`), shift-equivariant `x_rel`, offline carry oracle. |

---

## 5. Complete Experimental Ledger (Section 4 Falsification, R9700, 12k Steps)

**Section 4 Pass Bars (all 5 required for full PASS — report final step-12k metrics only, never best-of-8 val peaks):**
1. **ID Exact Match:** `> 95%` across all 4 tasks (`1,000 mod_add + 1,000 mod_affine + 1,000 linear_eq + 2,380 mul = 5,380` total)
2. **OOD `3×3` Length Generalization:** `>= Baseline - 2%` *(note: trivial as a pass bar when Baseline is `0.00%`; the substantive result is `99.3%` exact match on strictly held-out `3×3` vs `0.00%`)*
3. **Val Refusal Calibration:** `ECE < 0.05`
4. **High-Precision Refusal:** `>= 99%` precision achievable (`coverage > 0`)
5. **Deep Gradient Health:** `||grad_breath_0|| / ||grad_breath_5|| >= 0.01`

| Run | Key Architectural / Physics Change | Params | ID Exact | `mod_add` | `mod_aff` | `lin_eq` | `mul 2×2` | `OOD 3×2` | `OOD 3×3` | ECE | Bars Passed | Key Takeaway |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Base (R6)** | Matched 24-step Looped Transformer (`aux=0.25`) | 417,713 | 53.22% | 8.2% | 17.7% | 63.2% | 66.6% | 0.0% | 0.0% | 0.2045 | 2/5 | Flat Transformer reference (`0.00%` OOD) |
| Run 2 | Soft AGC `6.0`, CB repulsion, pure continuous Wave | 398,987 | 50.02% | 6.1% | 15.4% | **86.9%** | 36.0% | 0.0% | 0.0% | 0.0974 | 2/5 | Continuous Wave excels at algebra, needs discrete carry |
| Run 4 | Prob-conv `DiscreteCarryALU` (`50/50` blend) | ~413.8k | 17.1% | — | — | 20.5% | — | 0.0% | 0.0% | 0.0265 | — | Uniform mod-10 prob-conv has zero Jacobian (`7e-6`) |
| Run 5 | Option 2 keyed carry register (`gb=-3.5`, `aux=0.0`) | 417,335 | 36.88% | 7.2% | 17.4% | 42.7% | 24.4% | 0.0% | 0.0% | 0.1031 | 2/5 | Register woke up (`0.76`, `0.16b`), ungated `carry_in` shocked 4.5k |
| Run 6 | Gated `embed_carry` + `--carry-aux-wt 0.25` | 417,335 | 48.88% | 16.7% | 18.2% | 62.7% | 41.0% | 0.0% | 0.0% | 0.1172 | 2/5 | `99.1%` 2×2 carry acc; carry-digit MLP still cross-joined `d1` |
| Run 7 | **5-Harmonic $\mathbb{Z}_{10}$ Phase Binding + Conj. Unbind** | 417,980 | 36.80% | 6.0% | 5.3% | 7.9% | 50.8% | 0.0% | 0.0% | **0.0369** | 3/5 | `3×1`/`1×3` hit `100%`, `ECE` passed; shared `gate_b` leaked to non-mul |
| Run 8 | Bias-free local-resonance valve + `vsp=0.02` | 418,475 | 42.36% | 18.6% | 21.3% | 17.6% | 45.3% | 0.0% | 0.0% | 0.1006 | 2/5 | Valve sealed (`0.000` on `lin`), `vsp=0.02` throttled `mul` |
| Run 9 | `harm_gain <= 2.5`, `vsp=0.002`, detached `nonmul` | 418,475 | 34.03% | 5.9% | 8.6% | 12.6% | 31.8% | 0.0% | 0.0% | **0.0331** | 3/5 | Exposed unclipped AdamW + `10×` physics LR spike at step 3k |
| Run 10 | Phase-preserving `grad_clip=1.0`, `phys_lr=2×`, `vsp=0.005` | 418,475 | 43.20% | 5.2% | 12.1% | 53.8% | 37.2% | 0.0% | 0.0% | 0.0549 | 2/5 | Goldilocks valve (`0.15%` non-mul / `91.9%` mul); isolated `muon_lr=0.015` crater |
| Run 11 | **`--muon-lr 0.0075`** (zero code change) | 418,475 | 48.98% | 7.1% | 16.5% | 52.0% | 59.0% | 0.0% | 0.0% | 0.5042 | 2/5 | **Zero craters!** Smooth climb, beat Base thru 6k, `3×3 d1=83.9%` |
| Run 12 | **Bottom-Up 2-Level Concept/Transformation Tree** | 405,804 | **58.29%** | 6.9% | 14.8% | 54.1% | 99.8% | 87.8% | 23.1% | 0.3786 | 3/5 | **First overall win (+5.1 pts, 11.9k fewer params)**, `100%` OOD carry acc |
| **Run 13** | **Pure op-resonance valve + digit-certainty `c_exit`** | **404,634** | **57.51%** | 5.7% | 16.1% | 49.6% | **100.0%** | **99.6%** | **99.3%** | 0.3300 | 3/5 | **Task 3 SOLVED (`100%` ID, `99.6%` `3×2`, `99.3%` `3×3` vs Base `0.0%`)** |
| **Run 14** | **`PrimeClockTree` (Tasks 0 & 1) + 4-way op router** | **428,706** | **90.24%** | **100.0%** | **69.0%** | **78.5%** | **100.0%** | **99.6%** | **99.3%** | **0.0339** | **4/5** | **Swept ALL 4 tasks + OOD + ECE (`0.0339`) + AURC (`0.020`) + Cov@99% (`52.3%`)!** |
| **Run 15** | **`InverseLinearTree` (Task 2) + 5-way router + `vsp=0.001`** | **429,262** | 88.31% | **99.9%** | 64.5% | 72.7% | **100.0%** | **99.5%** | **99.3%** | 0.0513 | 3/5 | Confirmed **mandatory-road starvation**: `g_lin=9.8%` (`g_wave=73.3%` on `lin`, `19.5%` on `aff`); `mul` 100% ID / 99.3% OOD |
| **Run 16A** | **I1 per-tree aux road (`--tree-aux-wt 0.25`, `seed=2026`)** | **429,262** | **95.45%** | **99.9%** | **82.9%** | **92.7%** | **100.0%** | **99.6%** | **99.3%** | **0.0439** | **5/5\*** | **5/5 (untwinned) + 4/4 guards!** `Cov@99%=92.36%`, `AURC=0.0074`, `g_lin=0.921`, un-gated `97.70%` (`lin/add/mul=100%`, `aff=87.6%`) |
| **Run 16T** | **Init/dropout twin of 16A (`--init-seed 2027`)** | **429,262** | 93.35% | **100.0%** | 73.9% | 90.3% | **100.0%** | **99.6%** | **99.0%** | **0.0483** | 4/5 | **Twin FAIL on ID (`<95%`), 4/4 guards PASS!** Un-gated `97.21%` (`lin/add/mul=100%`, `aff=85.0%`); `d0/d1` dragged by `~8%` raw `wave_digit_logits` |
| **Run 17A** | **I3 probability-space mixture (`log Σ g_k p_k`, `seed=2026`)** | **429,262** | **97.73%** | **100.0%** | **87.9%** | **100.0%** | **99.9%** | **99.7%** | 98.0% | **0.0388** | **5/5†** | **5/5 Sec-4 PASS, 1/5 guard FAIL (`OOD 3×3=98.0% < 98.5%`)!** `Cov@99%=98.7%`, `AURC=0.00066`, valves `99.4–100%` sealed; `mul` lacked `carry_digit_logits` in `tree_aux` |
| **Run 18A** | **I4 symmetric 4-tree aux + ckpt + Cutoff A/B (`seed=2026`)** | **429,262** | **97.84%** | **100.0%** | **88.4%** | **100.0%** | **100.0%** | **99.5%** | **99.6%** | **0.0368** | **5/5\*** | **5/5 bars + 5/5 guards PASS (untwinned)!** `Cov@99%=98.81%`, `AURC=0.00116`, Step-1.5k HIT (`75.4%/90.4%`); Cutoff B `core=0`: `ID=97.84%`, `ECE=0.0318`, `Cov@99%=88.88%` |

---

## 6. Dead Ends & Falsified Pitfalls (Do Not Repeat)

Save future cycles by avoiding every mechanism we already tested and falsified:

1. **Uniform mod-10 probability convolution (`Run 4`):** Has an identically zero Jacobian (`~7e-6`) at uniform init; never wakes up. Use complex phase binding + conjugate unbinding instead.
2. **Un-gated carry injection into the continuous core (`Run 5`):** Injecting sharp carry keys into algebra/modular tasks shocks the core mid-run. Always gate carry feedback with the multiplication route `g_mul`.
3. **Shared global valve bias `gate_b` (`Run 7`):** Multiplication pulls `gate_b` positive and drags non-mul tasks open (`0.56–0.74`), destroying algebra. Always use a **bias-free** 2-layer `op_embed` network competing against a fixed `wave_floor = +3.5`.
4. **Per-breath local valve `gate_loc_w` (`Run 12`):** On `2×2` training data, breaths `d4`/`d5` are always `0`, so `gate_loc_w` learns to shut the valve at top digits — causing unseen `3×3` to decay from `83.1% → 23.1%`. Keep operator routing strictly **breath-invariant**.
5. **`muon_lr = 0.015` / unclipped AdamW / `10×` physics LR (`Runs 8–10`):** Causes 24-beat resonant rattling and sudden mid-run craters (`sigma` blows up `5×`, Cutting Board collapses `21° → 14°`). Keep `--muon-lr 0.0075`, `--grad-clip 1.0`, `--physics-lr-mult 2.0`.
6. **Unanchored modular clock faces or raw `cos(theta)` angles (`Run 14 PoC`):** Leaving both operand waves and readout clock unanchored hits a rotational grokking symmetry saddle (`6%–13%`), and optimizing raw scalar angles gets stuck in cosine local minima. Anchor *only* the universal DFT clock face and optimize learned `(re, im)` unit-disk complex coordinates.
7. **4-leaf `(a0,b0)...(a1,b1)` split for `mod_affine` (`Run 15 PoC`):** Converged slower (`58.6%` @ 2k) than Run 14's factorized `PrimeClockTree` (`73.9%` @ 2k → `88.3%` @ 6k standalone).
8. **Unfactorized / large-init digit weights in `InverseLinearTree` (`Run 15 PoC`):** Tenth-scale (`XC / 10`) stalled at `8.3%`, and unfactorized large random init (`w_d2 * 10`) trapped individual hundreds digits negative (`90.6%`). Factorizing `w_dig * p_scale` with small `0.1` init + integer `XC in [-50..50]` + Laplace kernel hit **`99.1%`** in 6.2s.
9. **Mandatory-road starvation of a new tree behind a small initial route gain (`Run 15`):** Because the flat Wave core already solves `linear_eq` at `~73–87%`, introducing `InverseLinearTree` at `g_lin = 0.029` with blurry initial sharpness `gamma = 2` starved its gradient (`g_lin` finished at `0.098`, `g_wave = 0.733`), and `wave_floor = +3.5` + weight decay capped unassisted modular routes around `~80%` (`18%–19.5%` leak to flat core) even at `valve_sparse_wt = 0.001`.
10. **Rank-limited `u(a)*v(b)` linear mixing for `mod_affine` (`Runs 14–16A`):** Following `u(a)*v(b)` with shared linear maps caps un-gated `mod_affine` at `~87.6–88.3%`.
11. **Harmonic-power `w = z_a^b · z_c`, `w^h` (`Run 16 P0`, banked):** Registered P0 scored **`7.7%`** (`< 88.3%` kill bar; `176×` oscillatory gradient through `z_a^b` and `w^h` swamped `psi_1`). Even detached and gauge-fixed by $\overline{\psi_1(0\mid P)}$, `val_aff` reached only `33.0%` at 3k steps despite `val_add = 100.0%`, confirming both preregistered risks (`b·h ≤ 176×` phase-residual amplification + oscillatory local minima). Run 16B was properly not fired.

---

## 7. Quick-Start Verification & Benchmark Commands

```bash
# 1. Core physics, unitarity, phase-shear, & calibration tests (14/14 PASS)
DEV=PCI+AMD PYTHONPATH=. .venv/bin/python tests/test_wave_v2_3.py

# 2. Section 4 data contracts, param parity, zero-WD MZI, & @TinyJit smoke (3/3 PASS)
DEV=PCI+AMD PYTHONPATH=. .venv/bin/python tests/test_wave_day1_falsification.py

# 3. Full 12,000-step Wave V2.3 Section 4 run (~35 min on R9700)
DEV=PCI+AMD PYTHONPATH=. .venv/bin/python -u scripts/run_wave_day1_falsification.py \
  --model wave --steps 12000 --batch-size 128 --eval-every 1500 \
  --muon-lr 0.0075 --grad-clip 1.0 --physics-lr-mult 2.0 \
  --valve-sparse-wt 0.001 --carry-gate-bias -3.5 --carry-aux-wt 0.25 \
  --out results/wave_day1_falsification_run15_wave.json

# 4. Matched Baseline (separate OS process, JIT=2 mandatory on gfx1201)
JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python -u scripts/run_wave_day1_falsification.py \
  --model baseline --wave-json results/wave_day1_falsification_run15_wave.json \
  --steps 12000 --batch-size 128 --eval-every 1500 --carry-aux-wt 0.25 \
  --out results/wave_day1_falsification_run15.json
```

---

## 8. Immediate Next Frontiers

1. **Close Wave V2.3 Ledger ([`docs/RUN18_PREREG.md`](RUN18_PREREG.md)):**
   - **Run 18A (`seed=2026`):** **5/5 Section 4 bars + 5/5 guards PASS (untwinned)** (`ID = 97.84%`, `OOD 3×2 = 99.50%`, `OOD 3×3 = 99.60%`, `ECE = 0.0368`, `Cov@99% = 98.81%`, `AURC = 0.00116`, `g0/g5 = 8.72`; Cutoff B proved `28,661` answering tree params produce 100% of answers and `ECE = 0.0318` alone, while the 367k core lifts `Cov@99%` from `88.88% → 98.81%`).
   - **Next (holding for Bryce's word):** Fire **`18T`** (init/dropout twin `--seed 2026 --init-seed 2027`) + fresh **`~429k` Matched Transformer Baseline** (`JIT=2`, `d=88, ff=248`, `0.13%` diff) to officially close V2.3 as a twinned 5/5 benchmark, then freeze V2.3.
2. **Start Wave V3 ([`docs/WAVE_V3_BLUEPRINT.md`](WAVE_V3_BLUEPRINT.md)) — Shared Composable Value Interface First:**
   - V2.3's trees read fixed `x_global` slots and output digit probabilities, so they cannot chain into arbitrary compositions like $a(bx+c)+d$.
   - **V3 Step 1:** Build a **shared wave-in / wave-out value representation** + **snap-per-hop cleanup** (fixing P0's compounding phase error) + elementary operators trained with the Algebraic-Grammar Nursery Loss, then test frozen-tree composition.
   - **V3 Step 2:** Add Romeo (candidate search / structure extraction from ambiguous or text inputs) and Juliet (snap-per-hop + exact substitution verification per `CLAUDE.md §9`).
2. **Scale Beyond Section 4:**
   - Arbitrary-width length generalization (`4×4`, `5×5`, multi-step chains).
   - **Shared-across-$P$ modular parameterization (prerequisite for unseen primes):** Note that `PrimeClockTree` currently stores separate per-modulus tables (`o_re[P, ...]`), and training only touches `P in {11, 13, 17, 19, 23}` (leaving the other 23 moduli untrained). Testing on unseen primes requires re-parameterizing operand waves to share weights across $P$ first.
   - Generalize from per-task algebraic trees toward reusable, composable operators unifying Wave V2.3 with the V1 Factor-Graph / MATH-500 architecture (`CLAUDE.md §9` Mirror Components).

---

*See also: [`README.md`](../README.md) · [`GEMINI.md`](../GEMINI.md) · [`CLAUDE.md`](../CLAUDE.md) · [`docs/RUN16_PREREG.md`](RUN16_PREREG.md) · [`docs/WAVE_V3_BLUEPRINT.md`](WAVE_V3_BLUEPRINT.md) · [`docs/SPEC_DYNAMICS_V2_3.md`](SPEC_DYNAMICS_V2_3.md) · [`docs/WAVE_V2_HANDOFF.md`](WAVE_V2_HANDOFF.md)*

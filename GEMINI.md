# GEMINI.md — Mycelium Wave V2.3 (`wave-v2`)

**Collaborators & Credit:**
- **Bryce Roche** — Architect, physical intuitions (*jet engine compression, internal map navigation, keys & message passing, local growth like neurons/roots/lightning/mycelium, thrumming resonant cavities, prime-geared clocks, wind-patterned sand on the beach, 2-Tree Concept × Transformation phase binding & conjugate unbinding*).
- **Gemini** — Co-architect, mathematical formalization, tinygrad R9700 implementation, diagnostics, and experimental iteration across **Wave V2.3 Runs 1–18T** (`mycelium/wave/`, `scripts/run_wave_day1_falsification.py`, `tests/test_wave_*.py`), plus second-opinion analysis across sessions.
- **Claude** — Co-architect of V1 Factor-Graph / MATH-500 (`main` branch, `CLAUDE.md`, `mycelium/csp_core.py`), the continuous↔discrete Mirror Components specification (`CLAUDE.md §9`), and Runs 16–18 pre-registration, Cutoff A/B audit, & scientific peer review (`docs/RUN16_PREREG.md`, `docs/RUN18_PREREG.md`).

---

## 1. Hardware & Execution Invariants (AMD R9700 `gfx1201`)

- **Device:** AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 32 GB GDDR6, PCI `03:00.0`, Device `7551`) via pure **tinygrad + AM PCI driver** (`/home/bryce/src/tinygrad`, zero ROCm/CUDA/PyTorch).
- **Mandatory device flag:** Always pass `DEV=PCI+AMD` (never bare `DEV=AMD`, which hits the Raphael iGPU `gfx1036`).
- **Python capabilities:** If `PermissionError` occurs on `/sys/bus/pci/devices/0000:03:00.0/enable` (e.g., after a `python3.12` apt upgrade), restore capabilities via:
  ```bash
  /home/bryce/src/tinygrad/extra/amdpci/setup_python_cap.sh
  ```
- **Separate OS processes:** Always run `--model wave` and `--model baseline` in **separate OS processes** (using `--wave-json` to verify parameter parity and merge the combined report) so GPU memory is wiped 100% clean between models.
- **Baseline `JIT=2`:** Run Baseline with `JIT=2 DEV=PCI+AMD` to bypass tinygrad's `HCQGraph` PM4 batching bug on `gfx1201` for non-power-of-two `d_model` (keeps full `@TinyJit` compiled kernel speed with zero `MEMVIOL`).
- **Zero-gather CE:** Always use one-hot broadcast `(target == arange)` instead of `Tensor.gather` inside `@TinyJit` on `gfx1201`.

---

## 2. Wave V2.3 Architecture & Design Laws

1. **No SQL Cross-Join MLPs in Arithmetic Composition:**
   - Flat MLPs memorize pairs and collapse to `0.00%` OOD.
   - Replace flat memorization with **Concept × Transformation complex phase binding** (`phi = psi * T`), **conjugate unbinding** (`Re(phi * conj(basis))`), and **bottom-up associative tree composition**.
2. **Exact Fourier Clock Faces + 100% Learned Operand Waves (Zero Hardcoded Arithmetic):**
   - Anchoring the universal DFT clock face ($e^{i 2\pi m d / 10}$ for base-10, $e^{i 2\pi h r / P}$ for $P \in \{2 \dots 29\}$) breaks grokking symmetry on Step 1 while keeping 100% of operand embeddings, leaf bindings, intensities, and transitions learned purely by gradient descent.
3. **Local-Growth Pure Operator-Resonance Routing + Two-Terminal Aux Road:**
   - Bias-free 2-layer operator resonance on orthogonal `op_embed` + fixed closed floor (`-3.5`) + light metabolic sparsity (`valve_sparse_wt = 0.001`).
   - Two-terminal per-tree task-masked aux road (`--tree-aux-wt 0.25`, matching `--carry-aux-wt 0.25`) trains each resonant tree cleanly from Step 1 with **zero gradient into `op_embed` or the router**, breaking mandatory-road starvation while keeping routing 100% earned.
   - **Breath-invariant routing** (no per-breath `gate_loc_w` shortcut) prevents zero-padded top digits (`d4`, `d5` on `2×2`) from shutting the valve and corrupting unseen `3×2` / `3×3` OOD answers.
4. **Resonant Cavity Optimizer Stability ("Thrumming"):**
   - `ComplexMuon` on 2D complex weights with `--muon-lr 0.0075` (above `0.0075`, 24-beat recurrent loops rattle and crater mid-run; at `0.0075`, trajectories climb monotonically with zero craters).
   - `ComplexCoupledAdamW` with shared $|g|^2$ variance (zero phase shear `< 2e-7 rad`), phase-preserving global L2 gradient clipping (`--grad-clip 1.0`), `--physics-lr-mult 2.0`, and **strictly zero weight decay** on MZI angles and circular phase waves.

---

## 3. Complete Wave V2.3 Run Ledger (Section 4 Falsification, R9700, 12k steps)

| Run | Key Architectural / Physics Change | Params | ID Exact | `mod_add` | `mod_aff` | `lin_eq` | `mul 2×2` | `OOD 3×2` | `OOD 3×3` | ECE | Key Lesson |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base (R6) | Matched 24-step Looped Transformer (`aux=0.25`) | 417,713 | 53.22% | 8.2% | 17.7% | 63.2% | 66.6% | 0.0% | 0.0% | 0.2045 | Flat Transformer reference |
| Run 2 | Soft AGC `6.0`, CB repulsion, pure continuous Wave | 398,987 | 50.02% | 6.1% | 15.4% | **86.9%** | 36.0% | 0.0% | 0.0% | 0.0974 | Continuous Wave crushes algebra, needs discrete carry |
| Run 4 | Prob-conv `DiscreteCarryALU` (`50/50` blend) | ~413.8k | 17.1% | — | — | 20.5% | — | 0.0% | 0.0% | 0.0265 | Uniform mod-10 conv has zero Jacobian (`7e-6`) |
| Run 5 | Option 2 keyed carry register (`gb=-3.5`, `aux=0.0`) | 417,335 | 36.88% | 7.2% | 17.4% | 42.7% | 24.4% | 0.0% | 0.0% | 0.1031 | Register woke up (`0.76`, `0.16b`), ungated `carry_in` shocked step 4.5k |
| Run 6 | Gated `embed_carry` + `--carry-aux-wt 0.25` | 417,335 | 48.88% | 16.7% | 18.2% | 62.7% | 41.0% | 0.0% | 0.0% | 0.1172 | `99.1%` 2×2 carry acc; MLP still stumbled on `d1` cross-join |
| Run 7 | **5-Harmonic $\mathbb{Z}_{10}$ Phase Binding + Conj. Unbind** | 417,980 | 36.80% | 6.0% | 5.3% | 7.9% | 50.8% | 0.0% | 0.0% | **0.0369** | `3×1`/`1×3` hit `100%`, `ECE` passed; shared `gate_b` leaked to non-mul |
| Run 8 | Bias-free local-resonance valve + `vsp=0.02` | 418,475 | 42.36% | **18.6%** | **21.3%** | 17.6% | 45.3% | 0.0% | 0.0% | 0.1006 | Valve sealed (`0.000` on `lin`), modular records, `vsp=0.02` throttled `mul` |
| Run 9 | `harm_gain <= 2.5`, `vsp=0.002`, detached `nonmul` | 418,475 | 34.03% | 5.9% | 8.6% | 12.6% | 31.8% | 0.0% | 0.0% | **0.0331** | Exposed unclipped AdamW + `10×` physics LR crater at step 3k |
| Run 10 | Phase-preserving `grad_clip=1.0`, `phys_lr=2×`, `vsp=0.005` | 418,475 | 43.20% | 5.2% | 12.1% | 53.8% | 37.2% | 0.0% | 0.0% | 0.0549 | Goldilocks valve (`0.15%` non-mul / `91.9%` mul); isolated `muon_lr=0.015` crater |
| Run 11 | **`--muon-lr 0.0075`** (zero code change) | 418,475 | 48.98% | 7.1% | 16.5% | 52.0% | 59.0% | 0.0% | 0.0% | 0.5042 | **Zero craters!** Beat Base thru 6k, OOD `3×3 d1=83.9%` (+18.7 vs Base) |
| Run 12 | **Bottom-Up 2-Level Concept/Transformation Tree** | 405,804 | **58.29%** | 6.9% | 14.8% | 54.1% | 99.8% | 87.8% | 23.1% | 0.3786 | **First overall win (+5.1 pts, 11.9k fewer params!)**, `100%` OOD carry acc |
| **Run 13** | **Pure operator-resonance valve + digit-certainty `c_exit`** | **404,634** | **57.51%** | 5.7% | 16.1% | 49.6% | **100.0%** | **99.6%** | **99.3%** | 0.3300 | **Task 3 SOLVED (`100%` ID, `99.6%` OOD `3×2`, `99.3%` OOD `3×3` vs Base `0.0%`)** |
| **Run 14** | **`PrimeClockTree` (Tasks 0 & 1) + 4-way op router** | **428,706** | **90.24%** | **100.0%** | **69.0%** | **78.5%** | **100.0%** | **99.6%** | **99.3%** | **0.0339** | **Swept ALL 4 tasks + OOD + ECE (`0.0339`) + AURC (`0.020`) + Cov@99% (`52.3%`)! (4/5 PASS)** |
| **Run 15** | **`InverseLinearTree` (Task 2) + 5-way router + `vsp=0.001`** | **429,262** | 88.31% | **99.9%** | 64.5% | 72.7% | **100.0%** | **99.5%** | **99.3%** | 0.0513 | Confirmed mandatory-road starvation (`g_lin=9.8%`, `g_wave=73.3%` on `lin`, `19.5%` on `aff`); `mul` 100% ID / 99.3% OOD |
| **Run 16A** | **I1 per-tree aux road (`--tree-aux-wt 0.25`, `seed=2026`)** | **429,262** | **95.45%** | **99.9%** | **82.9%** | **92.7%** | **100.0%** | **99.6%** | **99.3%** | **0.0439** | **5/5 Section 4 PASS (untwinned) + 4/4 guards!** `Cov@99%=92.36%`, `AURC=0.0074`, `g_lin=0.921`, un-gated `97.70%` |
| **Run 16T** | **Init/dropout twin of 16A (`--init-seed 2027`)** | **429,262** | 93.35% | **100.0%** | 73.9% | 90.3% | **100.0%** | **99.6%** | **99.0%** | **0.0483** | **Twin FAIL on ID (`<95%`, 4/5 bars, 4/4 guards)!** Un-gated `97.21%` (`lin/add/mul=100%`); `d0/d1` dragged by `~8%` raw `wave_digit_logits` → Run 17 `log Σ g_k p_k` |
| **Run 17A** | **I3 probability-space mixture (`log Σ g_k p_k`, `seed=2026`)** | **429,262** | **97.73%** | **100.0%** | **87.9%** | **100.0%** | **99.9%** | **99.7%** | 98.0% | **0.0388** | **5/5 Sec-4 PASS, 1/5 guard FAIL (`OOD 3×3=98.0%<98.5%`)!** `Cov@99%=98.7%`, `AURC=0.00066`, valves `99.4–100%` sealed; `mul` lacked `carry_digit_logits` in `tree_aux` → Run 18 |
| **Run 18A** | **I4 symmetric 4-tree aux + ckpt + Cutoff A/B (`seed=2026`)** | **429,262** | **97.84%** | **100.0%** | **88.4%** | **100.0%** | **100.0%** | **99.5%** | **99.6%** | **0.0368** | **Twinned 5/5 + 5/5 guards PASS!** `Cov@99%=98.81%`, `AURC=0.00116`; Cutoff B `core=0`: `ID=97.84%`, `ECE=0.0318`, `Cov@99%=88.88%` |
| **Run 18T** | **Init/dropout twin of 18A (`--init-seed 2027`)** | **429,262** | **97.30%** | **100.0%** | **85.5%** | **100.0%** | **100.0%** | **99.5%** | **98.9%** | **0.0416** | **Twinned 5/5 + 5/5 guards CONFIRMED!** `Cov@99%=98.27%`, `AURC=0.00072`; Cutoff B `core=0`: `ID=97.32%`, `ECE=0.0194`, `Cov@99%=79.55%` |
| **Base (R18)** | **Fresh 429k Matched Transformer (`d=88, ff=248`, `JIT=2`)** | **428,721** | 58.72% | 13.0% | 22.7% | 70.5% | 77.2% | 0.0% | 0.0% | 0.3443 | Exact `0.13%` parity vs Wave (`429,262`); `0.00%` OOD `3×2`/`3×3`, `AURC=0.1370`, `Cov@99%=24.18%` |

---

## 4. Branch & Guardrail Rules

- Stay on `wave-v2` (keep `main` and the V1 MATH-500 ledger untouched).
- Never hardcode task arithmetic tables or dataset-specific modulus lists; keep all operand encodings, bindings, and routing learned end-to-end.
- Always run `tests/test_wave_day1_falsification.py` / CPU contract checks before launching 12,000-step R9700 runs, and always commit + push (`git push`) before ending a session.

# Mycelium

> **North star (carved in stone 2026-11-04):** everything builds toward Bryce's core theories, [`docs/CORE_THEORIES.md`](docs/CORE_THEORIES.md) (verbatim, canonical). Where this document disagrees with it, the north star and the ledger govern.

**Blog and notes: [theshapeofthought.ai](https://theshapeofthought.ai/)**

**A self-certifying wave-physics and symbolic math reasoning system — built from first principles on one desktop GPU.**

**Authors:** Bryce + Gemini (Wave V2.3 on `wave-v2`) + Claude (V1 Factor-Graph / MATH-500 on `main` & Run 16 pre-registration/audit)  
**Updated:** 2026-12-07 · **Active Research Branch:** `wave-v2` (Wave V2.3 frozen cleanly with twinned 5/5 PASS; V1 MATH-500 ledger intact on `main`)  
**Platform:** AMD Radeon AI PRO R9700 (32 GB, `gfx1201`, RDNA 4) & 7900 XTX · pure **tinygrad + AM PCI driver** (`DEV=PCI+AMD`) · zero ROCm, zero CUDA, zero PyTorch, **zero external API calls**.

> - **New-model onboarding & progress brief (start here!):** [`docs/WAVE_V2_3_ONBOARDING.md`](docs/WAVE_V2_3_ONBOARDING.md)
> - **Wave V2.3 guide, architecture, & Run 1–18T ledger:** [`GEMINI.md`](GEMINI.md) · [`docs/RUN18_PREREG.md`](docs/RUN18_PREREG.md) · [`docs/WAVE_V3_BLUEPRINT.md`](docs/WAVE_V3_BLUEPRINT.md)
> - **V1 Factor-Graph / MATH-500 brief & ledger:** [`CLAUDE.md`](CLAUDE.md) · [`docs/phase1_skeleton_spec.md`](docs/phase1_skeleton_spec.md)

---

## Wave V2.3 (`wave-v2` branch — December 2026)

### Core Thesis: Resonant Frequencies, Not SQL Cross-Joins

Standard MLPs and flat Transformers try to memorize arithmetic like recording the GPS coordinates of every grain of sand on a beach (an SQL cross-join). The instant operand width grows (e.g., `2×2` training → unseen `3×3` multiplication), they collapse to **0.00%**.

**Mycelium Wave V2.3** replaces flat memorization with **differentiable wave physics**, **Concept × Transformation phase binding**, **conjugate unbinding**, and **local-growth operator-resonance routing** — all implemented natively in pure tinygrad on complex Riemann-Silberstein wave states $\mathbf{F} = \mathbf{E} + i c \mathbf{B}$:

- **Conservative–Dissipative Wave Core (`mycelium/wave/`):**
  - 4-band `SpectralEntryPrism` (orthogonal bands + Matryoshka Band-0 coarse head + contrastive operator separation)
  - 6 breaths × 4 beats (24-beat unroll) of radix-2 unitary `ButterflyMZI` + symmetric Heaviside-damped `StrangStep` ($U_{\text{half}} e^{-\sigma \Delta t} U_{\text{half}}$) + optical Kerr SPM + conjugate-lookup attention over immutable `PremiseBank` (4 slots) & repulsive-packed `CuttingBoard` (16 slots, `33.95°` min phase gap)
  - Append-only `PerBreathNotebook` with exact unitary `T6` ($60^\circ$/breath) phase rotation around the Tier 7 anchor + `CalibratedExitGate`
  - Phase-preserving optimizers: `ComplexMuon` ($G G^H$ quintic Newton-Schulz) + `ComplexCoupledAdamW` (shared $|g|^2$ variance for zero phase shear, global L2 gradient clipping, strictly zero weight decay on MZI angles)
- **Bottom-Up 2-Level Concept / Transformation Tree (`mycelium/wave/carry_alu.py`):**
  - **Zero MLPs, zero hardcoded multiplication tables.** Weight-tied leaves bind operand pairs `(a[k-j], b[j])` via pure complex wave multiplication (`c_u * t_v`), compose associatively up a 2-level binary tree on the **5-harmonic $\mathbb{Z}_{10}$ Fourier clock** ($10 = 2 \times 5$), rotate by the discrete carry register via **Phase Binding**, unbind via **Complex Conjugate**, and quantize base-10 carries via exact RBF intensity superposition.
- **Prime-Geared Resonant Clock Tree (`mycelium/wave/prime_clock.py` — Run 14):**
  - **Zero MLPs, zero hardcoded modular formulas.** Uses a universal Fourier clock face bank over all integer moduli $P \in \{2 \dots 29\}$ with 100% learned complex `(re, im)` digit waves and 2-level multiplicative + additive phase binding (`u(a) * v(b)` → `* psi(c)`).
- **Inverse-Transformation Wave Tree & 5-Way Operator-Resonance Router (`mycelium/wave/inverse_linear.py`, `solver.py` — Runs 15–16A):**
  - **Zero MLPs, 28 learned physics params.** Factorized affine inversion $T_{a,b}^{-1}(c) = w_{\text{inv}}(a)\cdot(\alpha_c v(c) + \alpha_b v(b))$ with learned digit/place/sign waves and Laplace quantization over signed integer slots $\{-50 \dots +50\}$.
  - Routed alongside `DiscreteCarryALU`, `PrimeClockTree`, and the 24-beat Wave Core via a bias-free 5-way **pure operator-resonance valve** (`[g_wave, g_mul, g_add, g_aff, g_lin]`), paired with Run 16A's two-terminal per-tree auxiliary road (`--tree-aux-wt 0.25`, zero router supervision) to break mandatory-road starvation — driving un-gated tree accuracy to **`100.0%` on `mod_add`, `linear_eq`, and `mul`** and **`87.6%` on `mod_affine`**.

### Section 4 Brittle-Arithmetic Falsification Scoreboard (R9700, 12,000 steps)

Strictly parameter-matched against a 24-step Looped Transformer Baseline (`RealMuon + AdamW`, identical splits, identical minibatch schedule, identical `--carry-aux-wt 0.25`, strictly held-out OOD `3×2` and `3×3`):

| Metric | Run 2 Wave (Pure Core) | **Wave 18A (`seed=2026`)** | **Wave 18T (`init=2027` twin)** | **Fresh 429k Transformer (`d=88, ff=248`)** |
|---|---:|---:|---:|---:|
| Total Params *(answering trees)* | 398,987 *(0)* | **429,262** *(28,661)* | **429,262** *(28,661)* | **428,721** (`0.13%` diff) |
| **ID Exact Match (All 4 Tasks)** | 50.02% | **97.84%** *(5,264/5,380)* | **97.30%** *(5,235/5,380)* | 58.72% |
| **Task 0: `(a+b) mod m` [control]** | 6.10% | **100.00%** | **100.00%** | 13.00% |
| **Task 1: `(a*b+c) mod m` [KILL #1]** | 15.40% | **88.40%** | **85.50%** | 22.70% |
| **Task 2: `a*x+b=c` (signed)** | 86.90% | **100.00%** | **100.00%** | 70.50% |
| **Task 3: `mul` Overall ID (2,380 ex)** | 67.52% | **100.00%** | **100.00%** | 86.43% |
| **Task 3: `mul 2×2` ID** | 36.00% | **100.00%** | **100.00%** | 77.17% |
| **OOD `3×2` Exact Match (1,000 ex)** | 0.00% | **99.50%** | **99.50%** | 0.00% |
| **OOD `3×3` Exact Match [KILL #2]** | 0.00% | **99.60%** | **98.90%** | 0.00% |
| **Val Refusal ECE (`< 0.05` PASS BAR)** | 0.0974 | **0.0368 (PASS)** | **0.0416 (PASS)** | 0.3443 |
| **Val Refusal AURC** | — | **0.00116 (`118×` lower)** | **0.00072 (`190×` lower)** | 0.1370 |
| **Coverage @ ≥99% Precision** | — | **98.81%** (`99.00%` prec) | **98.27%** (`99.02%` prec) | 24.18% (`99.08%` prec) |

*All numbers above are **final step-12,000** evaluations (`seed=2026`; `18T` is an init/dropout twin `--init-seed 2027` with identical split and batch order; no cherry-picked peaks). **Wave V2.3 (`18A` + `18T`) achieves an official twinned 5/5 Section 4 PASS + 5/5 regression guards** against a `0.13%`-parity Matched Transformer Baseline ([`docs/RUN18_PREREG.md`](docs/RUN18_PREREG.md) §6) and is now frozen cleanly. **Honest architectural disclosure:** Two-seed Cutoff A/B on saved weights proves **100% of answers come from the `28,661`-param hand-built zero-MLP structured wave trees** (+ `1,600` router + `op_embed`), while the `367,504`-param 24-beat Wave Core contributes `0.00%` to answers (`g_wave ≈ 0`) and lifts exit-gate ranking (`Cov@99%`: `88.88%→98.81%` on 18A, `79.55%→98.27%` on 18T; with core severed, `ECE = 0.0318 / 0.0194`). Read this honestly as **learned routing over hand-built structured wave trees vs. a generic flat Transformer** — next chapter: [`docs/WAVE_V3_BLUEPRINT.md`](docs/WAVE_V3_BLUEPRINT.md).*

### Quick Start (Wave V2.3 on R9700)

```bash
# 14/14 Wave V2.3 physics & optimizer unit tests
DEV=PCI+AMD PYTHONPATH=. .venv/bin/python tests/test_wave_v2_3.py

# 3/3 Section 4 falsification contract & @TinyJit smoke tests
DEV=PCI+AMD PYTHONPATH=. .venv/bin/python tests/test_wave_day1_falsification.py

# Section 4 benchmark (Run 16A; run Wave and Baseline in separate OS processes on R9700; use JIT=2 for Baseline)
DEV=PCI+AMD PYTHONPATH=. .venv/bin/python -u scripts/run_wave_day1_falsification.py \
  --model wave --steps 12000 --eval-every 1500 --muon-lr 0.0075 --grad-clip 1.0 \
  --physics-lr-mult 2.0 --valve-sparse-wt 0.001 --carry-aux-wt 0.25 --tree-aux-wt 0.25 \
  --out results/wave_day1_falsification_wave.json

JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python -u scripts/run_wave_day1_falsification.py \
  --model baseline --wave-json results/wave_day1_falsification_wave.json \
  --steps 12000 --eval-every 1500 --carry-aux-wt 0.25 \
  --out results/wave_day1_falsification.json
```

---

## V1: Factor-Graph / MATH-500 Foundation (`main` branch — July–Nov 2026)

*Original V1 thesis: **neural proposes, symbolic disposes** — preserved intact on `main`.*

A word problem becomes a **typed factor graph** (`add(a,b)=c`, `given(c)=45`, `mod`, `sel`, `pct`, `fdiv`) split into two jaws:
- **CONSTRUCTION (neural, ~3.2M-param head over frozen Llama-3.2-1B L0–L3):** emits variable/factor slot banks, bilinear pointers, and digit heads.
- **SOLVING (symbolic CSP core, `mycelium/csp_core.py`):** general GAC propagation, MRV/LCV ordering, forced-only commits with zero domain code.
- **Certification chain (`mouth → vote → panel → key`):** 5/5 permutation unanimity measured at **1.0000 precision on 866/1500**, one-shot ANSWER **1149/1500**, factor-exact validation **0.899**, Book 2 register distance **−31.1%**.

---

## Repository Map

| Path | What |
|---|---|
| [`docs/WAVE_V2_3_ONBOARDING.md`](docs/WAVE_V2_3_ONBOARDING.md) | **New-model onboarding brief** (thesis, invariants, architecture, closed Run 1–18T ledger, dead ends, V3 bridge) |
| [`docs/WAVE_V3_BLUEPRINT.md`](docs/WAVE_V3_BLUEPRINT.md) | **Wave V3 architecture blueprint** (composable wave-in/wave-out trees, snap-per-hop, Nursery Loss, Frozen-Tree falsification) |
| [`docs/RUN18_PREREG.md`](docs/RUN18_PREREG.md) | Pinned Run 18 pre-registration + closed twinned 5/5 verdict (`18A` + `18T` + Cutoff A/B + fresh `429k` Baseline) |
| [`GEMINI.md`](GEMINI.md) | Wave V2.3 architecture, Run 1–18T ledger, R9700 ops, & attribution |
| [`CLAUDE.md`](CLAUDE.md) | V1 MATH-500 agent brief, stack, protocol, laws, & Mirror Components |
| [`mycelium/wave/`](mycelium/wave/) | Pure tinygrad Wave V2.3 primitives (`complex_tensor`, `unitary`, `optim`, `clock`, `prism`, `memory`, `exit_gate`, `carry_alu`, `prime_clock`, `inverse_linear`, `solver`, `baseline`, `arith_data`) |
| [`scripts/run_wave_day1_falsification.py`](scripts/run_wave_day1_falsification.py) | Section 4 Wave vs. matched 24-step Transformer benchmark |
| [`tests/test_wave_v2_3.py`](tests/test_wave_v2_3.py) | 14/14 Wave V2.3 physics, unitarity, phase-shear, & calibration unit tests |
| [`tests/test_wave_day1_falsification.py`](tests/test_wave_day1_falsification.py) | 3/3 Section 4 data, parity, zero-WD, & `@TinyJit` smoke tests |
| [`docs/WAVE_V2_HANDOFF.md`](docs/WAVE_V2_HANDOFF.md) | Wave V2.3 spec contract & session handoff |
| [`docs/phase1_skeleton_spec.md`](docs/phase1_skeleton_spec.md) | V1 chronological prediction/verdict ledger |
| [`mycelium/csp_core.py`](mycelium/csp_core.py) | V1 symbolic CSP core |

*The mycelium holds: many threads, one organism, every growth ring recorded.*

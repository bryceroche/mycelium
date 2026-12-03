# Mycelium Wave V2.3 — Session Handoff (`wave-v2`)

**Date:** 2026-12-03  
**Branch:** `wave-v2` (branched cleanly off `main`; `main` and `binding-comprehension` V1 MATH-500 ledger are untouched)  
**Hardware:** AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 32 GB GDDR6, PCI `03:00.0`, Device `7551`)  
**Tinygrad invocation (MANDATORY):** Always use `DEV=PCI+AMD` (never bare `DEV=AMD`, which hits the Raphael iGPU `gfx1036`).

---

## 1. Completed This Session

### Hardware & Stack Verification
- Confirmed R9700 (`gfx1201`) live via `DEV=PCI+AMD` (`PCIIface`, `AMDLLVMCompiler`, tinygrad editable install at `/home/bryce/src/tinygrad`, Navi48 firmware cached).
- Root-cause performance fix in `ComplexTensor.matmul`: adding `.contiguous()` on `(re + im)` and diamond intermediates `p1, p2` fixed a tinygrad tiled-GEMM fusion miss and unlocked the theoretical **4/3 = 1.33×** Gauss 3-matmul speedup across all sizes:
  - `256×256`: `0.097 ms` vs `0.105 ms` (`1.09×`)
  - `512×512`: `0.145 ms` vs `0.160 ms` (`1.11×`)
  - `1024×1024`: `0.762 ms` vs `1.013 ms` (`1.33×`)
  - `2048×2048`: `9.269 ms` vs `11.554 ms` (`1.25×`)

### Frozen Contract & Day-1 Minimal Scope Landed
- `docs/SPEC_DYNAMICS_V2_3.md` — cleaned contract from Downloads (`line 117` typo fixed) + Day-1 Minimal Scope addendum (Butterfly MZI + final diagonal phase layer, Heaviside distortionless symmetric damping / Riemann-Silberstein $\mathbf{F} = \mathbf{E} + i c \mathbf{B}$ framing, zero weight decay on MZI angles).
- `mycelium/wave/` (pure tinygrad, zero ROCm/PyTorch boilerplate, zero `csp_core.py` in inference):
  - `complex_tensor.py` — `ComplexTensor(re, im)`, `ComplexLinear`, Gauss 3-matmul / Naive 4-matmul toggle
  - `unitary.py` — radix-2 `ButterflyMZI` + final diagonal phase $e^{i\psi}$ + exact adjoint `.inverse()`, symmetric `StrangStep` ($U_{\text{half}} e^{-\sigma \Delta t} U_{\text{half}}$), `apply_agc`, `apply_velocity_floor`, learned lead-lag $\Delta\phi_{RJ}$
  - `optim.py` — `ComplexMuon` ($G G^H$ quintic/cubic Newton-Schulz) + `ComplexCoupledAdamW` (shared $v_t$, zero phase shear, strict zero weight decay on MZI angles)
  - `clock.py` — `TemporalClock` (T6/T8 + T9 ablation) + unitary $60^\circ$ `t6_rotate_around_anchor`
  - `prism.py` — 4-band `SpectralEntryPrism`, Matryoshka Band-0 coarse head, batch-invariant multi-positive `contrastive_operator_loss`
  - `memory.py` — `CuttingBoard` `(B, 16, D) + c` (soft eviction + repulsive packing), `PremiseBank` `(B, 4, D)`, append-only `PerBreathNotebook` `(B, 6, D) + c`, Brier/BCE oracle losses
  - `exit_gate.py` — `CalibratedExitGate` + exact `compute_ece`, `compute_aurc`, `evaluate_refusal_gate`

### Unit Test Suite — 14/14 PASS on R9700
Run command:
```bash
DEV=PCI+AMD PYTHONPATH=. .venv/bin/python tests/test_wave_v2_3.py
```
Last verified run: **14/14 PASSED in 53.90s** (`max_phase_shear = 2.38e-07 rad`, MZI $\|U^H U - I\|_F = 2.22\text{e-}06$, MZI WD drift `= 0.0`, `grad_b0/b5 = 0.956` under max damping $\sigma = 0.5$ × 24 beats, `ECE = 0.0300`, `AURC = 0.2452 < random 0.5205`).

---

## 2. Guardrails in Effect (Do Not Violate)

1. **Stay on `wave-v2`:** Keep `main` and the Dec 25 V1 MATH-500 ledger untouched.
2. **Day-1 Minimal Scope — keep these DEFERRED until first arithmetic numbers land:**
   - 64-dim Mini-Breathing Pilot (`test_pilot_torque`)
   - Dual Trees & STE slit valves (`test_valve_elastic`)
   - Poincaré/Möbius foveal lens (`test_mobius_invertible`)
   - 4-couple Saddle-to-Bowl cascade (`test_bowl_cascade`)
3. **Physics / Optimizer invariants:**
   - Strictly **zero weight decay** on MZI angles (`thetas`, `phis`, `psi`).
   - Do **not** overload `re`/`im` as Concepts vs. Operators; `ComplexTensor(re, im)` is the Riemann-Silberstein dynamical pair $\mathbf{F} = \mathbf{E} + i c \mathbf{B}$, while Concepts ($z$) and Transformations ($U$) stay separated via the Entry Prism.
   - Use **little-endian digit order** (least significant digit first) for all carry-bit tasks.

---

## 3. Exact Next Step After Reboot

Build and run the **Section 4 Day-1 Falsification Test** on the R9700:
1. **Synthetic 4-task mixed-length arithmetic dataset generator** (`mycelium/wave/arith_data.py`), little-endian encoding, zero prose, with offline oracle intermediate derivation labels (for slot/notebook $c_i$ supervision) and varying coarse labels (sign, parity, digit count for Band-0 Matryoshka):
   - Task 1: `(a + b) mod m` (native rotation control)
   - Task 2: `(a * b + c) mod m` (true wave computation)
   - Task 3: `a * x + b = c` (signed integer solution, multi-step linear eq)
   - Task 4: Multi-digit multiplication (train on 2-digit × 2-digit; eval held-out 2-digit ID + **3-digit × 3-digit length generalization**)
2. **Day-1 V2.3 Wave Solver** (`mycelium/wave/solver.py`):
   - Composes `SpectralEntryPrism` → 6 breaths × 4 beats = 24 beats of `StrangStep` (Butterfly MZI + symmetric Heaviside damping) + `TemporalClock` (T6/T8) + `CuttingBoard` + `PremiseBank` + append-only `PerBreathNotebook` → `CalibratedExitGate`.
   - Trained with `ComplexMuon` (2D complex weights) + `ComplexCoupledAdamW` (zero WD on MZI angles), `@TinyJit` training step, logging per-beat gradient ratio `||grad_breath_0|| / ||grad_breath_5||` from Step 1.
3. **Matched-Parameter 24-Step Baseline** (`mycelium/wave/baseline.py`):
   - Same parameter count Transformer (or LSTM) unrolled 24 steps on the exact same dataset, batching, and compute budget.
4. **Benchmark Runner** (`scripts/run_wave_day1_falsification.py`):
   - Evaluates against the Section 4 pass bar:
     - ID exact-match accuracy `> 95%`
     - 3-digit length generalization competitive with or superior to the matched 24-step baseline
     - Calibrated refusal precision `> 99%` on accepted answers, `ECE < 0.05`
     - Gradient health `||grad_breath_0|| / ||grad_breath_5|| >= 1e-2`
   - Kill/pivot signal: if carry-bit accuracy or 3-digit length generalization plateaus well below the matched baseline despite passing all unit tests, pivot to a dedicated discrete ALU/register head rather than pure phase locking.

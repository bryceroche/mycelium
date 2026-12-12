# GEMINI.md — Mycelium (the pure Breathing Transformer line, from 2026-12-12)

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

## 2. Architecture & rules
- **The architecture is defined by `docs/BREATHING_TRANSFORMER_CANONICAL.md`** (Bryce, 12-12): check every proposal against its §11
  checklist. A chassis that violates a hard exclusion is a diagnostic control only.
- **The protocol, laws and engineering rules are in `CLAUDE.md`** (the same rules bind every agent): registered predictions pinned
  before any measurement, Bryce's word before GPU training runs, one GPU job at a time under `flock .cache/gpu.lock`.
- Wave V2.3 (Runs 1–18T, the two-tree + PrimeClockTree evidence: 97.84% / 97.30% ID twinned vs 58.72% matched transformer) is summarized
  in `docs/LEDGER.md`; its code, run table and laws are at tag `pre-bt-cleanup-2026-12-12` (`GEMINI.md`, `mycelium/wave/`).
- Never hardcode task arithmetic tables or dataset-specific modulus lists; keep encodings, bindings and routing learned.
- Run the CPU contract tests (`tests/test_wave_v3_*.py`) before launching GPU runs; commit + push before ending a session.

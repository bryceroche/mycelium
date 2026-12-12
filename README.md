# Mycelium

A neural-symbolic reasoning system for natural-language math, built on **the pure Breathing Transformer**: no dot-product attention,
no RoPE, no residual stream, no MLP, no dense weight matrices. Instead: phase binding and conjugate unbinding, message passing on a
T256 bus with a notebook, two geared clocks (prime and log10), two trees (concepts and transformations), Romeo/Juliet couples
alternating between exploring and locking down, and a symbolic solver that certifies every step. Neural proposes, symbolic disposes.

- Architecture: [`docs/BREATHING_TRANSFORMER_CANONICAL.md`](docs/BREATHING_TRANSFORMER_CANONICAL.md)
- North star: [`docs/CORE_THEORIES.md`](docs/CORE_THEORIES.md)
- Ledger: [`docs/LEDGER.md`](docs/LEDGER.md) · agent brief: [`CLAUDE.md`](CLAUDE.md) / [`GEMINI.md`](GEMINI.md)

Benchmarks: GSM8K (step programs with a counterfactual fixture) on the way to MATH-500, which is measured and never trained on.
Hardware: one AMD R9700 via tinygrad and the AM driver (no ROCm, no CUDA, no PyTorch).

Run an arm: `JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python3 scripts/run_wave_v3_step3.py --arm S3_PBT --seed 2026`

History: everything before the 2026-12-12 reset is at tag `pre-bt-cleanup-2026-12-12` and on branches `wave-v3` /
`binding-comprehension`.

# Mycelium

A neural-symbolic reasoning system for natural-language math, built on **the pure Breathing Transformer**: no dot-product attention,
no RoPE, no residual stream, no MLP, no dense weight matrices. Instead: phase binding and conjugate unbinding, message passing on a
T256 bus with a notebook, two geared clocks (prime and log10), two trees (concepts and transformations), Romeo/Juliet couples
alternating between exploring and locking down, and a symbolic solver that certifies every step. Neural proposes, symbolic disposes.

- Architecture: [`docs/BREATHING_TRANSFORMER_CANONICAL.md`](docs/BREATHING_TRANSFORMER_CANONICAL.md)
- North star: [`docs/CORE_THEORIES.md`](docs/CORE_THEORIES.md)
- Ledger: [`docs/LEDGER.md`](docs/LEDGER.md) · agent brief: [`CLAUDE.md`](CLAUDE.md) / [`GEMINI.md`](GEMINI.md)

## First result: rel-DSL (2026-12-14)

![rel-DSL DEEP accuracy vs breaths](docs/figures/rel_dsl_breaths.svg)

A synthetic relational-program rung: train on 47 programs of depth <= 2, test on 988 of depth 5-9. Both engines are trained at
10 breaths and then given more breaths at inference only. Bars were pinned before every read; scores are identical with each item's
factors shuffled (the fixture lists factors in solution order, so every number above is re-scored order-free).

| breaths at inference | 10 | 16 | 20 | 24 |
|---|---|---|---|---|
| pure BT wave engine (NOBIAS, 7,681 params, mean of 4 seeds) | 0.940 | 0.991 | 0.998 | **0.9998** |
| attention notebook (TGNOTEBOOK, 742,976 params, mean of 2 seeds) | **0.970** | 0.969 | 0.954 | 0.924 |

At its training budget the attention comparator leads. Given more breaths, the wave engine converges (monotone on every seed, zero
wrong commits; one item wrong of 3,953 at 24) while the comparator drifts. Scope: one synthetic rung, inference-only extrapolation; it
says nothing yet about English text. Verdicts: [`docs/V3_REL_DSL_NB16_PREREG.md`](docs/V3_REL_DSL_NB16_PREREG.md),
[`docs/V3_REL_DSL_NB24_PREREG.md`](docs/V3_REL_DSL_NB24_PREREG.md); numbers: [`docs/figures/rel_dsl_breaths.json`](docs/figures/rel_dsl_breaths.json)
(regenerate: `scripts/plot_rel_dsl_breaths.py`).

Benchmarks: GSM8K (step programs with a counterfactual fixture) on the way to MATH-500, which is measured and never trained on.
Hardware: one AMD R9700 via tinygrad and the AM driver (no ROCm, no CUDA, no PyTorch).

Run an arm: `JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python3 scripts/run_wave_v3_step3.py --arm S3_PBT --seed 2026`

History: everything before the 2026-12-12 reset is at tag `pre-bt-cleanup-2026-12-12` and on branches `wave-v3` /
`binding-comprehension`.

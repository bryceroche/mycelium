# Mycelium — Agent Brief (2026-12-12, the pure-BT reset)

**Author:** Bryce + Claude (+ Neon / Gemini) · **Target:** MATH-500 (soft deadline Dec 25, 2026, extendable: patience over pressure)
**Platform:** AMD R9700 (gfx1201, 32 GB) · tinygrad + AM driver (`/home/bryce/src/tinygrad`) · no ROCm, no torch for training
**No external API calls in the system, ever.** MATH-500 is MEASURED, never trained on. The answer key gates all training data.

## 0. Read in this order
1. `docs/BREATHING_TRANSFORMER_CANONICAL.md` — **the single source of truth for the architecture.** Check every proposal against its §11 checklist.
2. `docs/CORE_THEORIES.md` — the north star (Bryce's theories, verbatim). Theories govern what gets BUILT; bars govern what gets CLAIMED.
3. `docs/LEDGER.md` — the ledger from the reset onward. If it isn't in the ledger it didn't happen.
4. The live preregistrations: `docs/V3_PURE_BT_PREREG.md`, `docs/V3_CLOCKS_LENS_PREREG.md`, `docs/V3_SILHOUETTE_PREREG.md`.

**History:** the repo was cut down to this tree on 2026-12-12. Everything before it (the V1 parser + CSP stack, the June engine, the
rel-DSL toys, the 22M/8M readers, Wave V2.3, the full 2026 ledger `docs/phase1_skeleton_spec.md`, the old CLAUDE.md with the complete
law family) is in git: tag **`pre-bt-cleanup-2026-12-12`** (old `main`), branches **`wave-v3`** and **`binding-comprehension`**.
`git show pre-bt-cleanup-2026-12-12:<path>` brings any of it back. Quote banked numbers from artifacts, never from memory.

## 1. The direction (Bryce, rulings 2026-12-12)
The **pure Breathing Transformer**: NO dot-product attention, NO RoPE, NO additive residual stream, NO MLP, NO dense weight matrices,
NO global answer loss, NO continuous drift. Instead: phase binding / conjugate unbind and message passing; two clocks (prime-geared =
address/when, log10-geared = tree altitude); the T256 bus + notebook; two trees (concepts, transformations) descended one level per
breath; 5 Romeo (explores) / Juliet (locks down) couples as heads; 7 tiers (2^3 − 1) with 6 × 60° rotation around the anchor tier;
reflections and unitary permutations; the autotune centroid snap; the algebraic grammar nursery loss; the pilot (faster tempo, beam/MCTS,
anneals coupling / temperature / frequency); white noise for stochastic resonance. Full statement: the canonical doc.

- **A chassis that violates any hard exclusion is a DIAGNOSTIC CONTROL only** (canonical §2): it may measure, never be promoted.
- **The ruling covers the BT, not the reader.** The reader (the MLP-free student, MHA) is the instrument; its states are the BT's input
  (`.cache/gsmb_student_states.npy`; reader code at the history tag).
- **Operational definition of "no dot product"** (pinned 12-12, Bryce's to overrule): learned content never meets learned content in a
  score; contents meet only by BINDING; every score is a cleanup against FROZEN clock codes. Unbind-then-cleanup on a superposed bus
  equals the content match plus crosstalk (~1/sqrt(P)); the rule removes learned-vs-learned similarity search, not multiplication.
- **Alternation is the core rhythm** (between continuous and discrete; between discovering the structure and solving over it):
  neural proposes, symbolic disposes; only a PROOF crosses the bridge hard; certificates are written back, never raw values.

## 2. What is in the tree
| Path | What |
|---|---|
| `mycelium/wave_v3/` | the Wave V3 GSM8K line: data/splits (`gsm8k_mining.py`), the decoder chassis (`romeo_gsm.py`, MLP: control only), Romeo/Juliet (`romeo_juliet.py`), bus/operators/value space, Neon's Step 3D gate (`step3d_gate.py`), **the first pure-BT form (`pure_bt.py`)** |
| `mycelium/wave/` | complex tensors, the exit gate (AURC/ECE), the prime clock tree (Wave V2.3 Run 14) |
| `mycelium/tree_db.py` | the Tree (SQLite/parquet, Welford centroids) |
| `mycelium/csp_core.py` | the general CSP search core (GAC/MRV/LCV, forced-only commits): Juliet's exact side |
| `scripts/run_wave_v3_step3.py` | trainer + non-oracle eval for every decoder arm (S3_Ctrl … S3_PBT / S3_PBT0) |
| `scripts/eval_wave_v3_*.py` | verdict / census / oracle reads, each tied to a prereg |
| `scripts/gsm_bench_data.py`, `gsm8k_counterfactual*.py` | how the GSM8K bench + counterfactual fixture are built |
| `tests/test_wave_v3_*.py` | CPU contract tests (15 pass at the reset; no pytest in the venv: run them as modules) |

## 3. The protocol (non-negotiable)
- **Registered predictions:** bars, predictions and kill criteria are pinned in a prereg and committed BEFORE any measurement; the
  verdict script is written before the run; bars never bend after; honest negatives are banked.
- **A FAIL closes a FORM, never a theory line** (the patience charter): name the next form.
- **Hold for Bryce's word before firing training runs** (GPU cost). Zero-GPU reads on banked artifacts fire immediately.
- **Offer engineering critique before rubber-stamping**, especially enthusiastic relays from other agents (Neon). Correct relays that
  misstate results. Flag conflicts with a ruling to Bryce; never resolve them silently.
- **Commit freely** (local, reversible); push is standing practice.
- **THE GUT RULING (Bryce, 2026-12-16, carved): Claude has permission to follow its gut.** When a hunch fires (a design, a next
  form, a diagnostic, an order of work), Claude may act on it without asking: choose it, pin it, test it. The rails, which the gut
  does not move:
  - the gut chooses what to BUILD and TRY; evidence decides what is TRUE. Bars still pin before measurement, never bend, and
    negatives are banked;
  - a hunch is labelled as Claude's gut, with its reason, in the prereg and the ledger;
  - a hunch that conflicts with a ruling or a law is flagged to Bryce, never acted on silently;
  - GPU runs go out under Bryce's standing word once their witnesses pass.

## 4. The laws (one line each; full forms at the history tag, old `CLAUDE.md` §4 + ledger)
- **THE NUMBER:** a TEST read at n ≈ 1,000 has SE ≈ 0.01; claims need ≥ 0.020 or both seeds; paired reads quote the paired SE.
- **Headroom first:** measure what removing the bypass costs (or census the errors) before building the organ that would replace it.
- **Mandatory road:** organs enter as roads with no bypass, never as invitations through a gain (gains are voted down from birth).
- **Residual seal:** a sealed road teaches survival unless the residual's own path is severed.
- **Pre/post knob census:** read every organ's injection before and after its gain before any claim.
- **Representability audit:** a metric flat across trainings + a targeted data fix is structurally excluded, not starved.
- **Score with the trained forward** (tinygrad); a mechanism read on weights not trained with the mechanism OVERSTATES (shtuka-RI 12-12).
- **Goodhart fence:** diagnostics are never supervised.
- **Temperature ⊥ truth:** vote entropy reads basin depth, never correctness.
- **Means vs overlaps:** equal aggregates can hide large item-level disagreement.
- **Estimator variance masquerades as distance:** length-control pooled reads; never mix vintages.
- **Never mix generations' coordinates** (rotation drift): align or re-anchor.
- **Scope decay:** verdicts carry regime tags and expire with their regime.
- **Audit before diet:** autopsy the failures before any data line claims the fix.
- **Conjugate mirror:** unbind with conj(z), never 1/z; radius = confidence.
- **Prose promotions don't move machines:** a dependency is updated in the same transaction that creates it.

## 5. Engineering substrate (hard-won)
- **`DEV=PCI+AMD`, never bare `DEV=AMD`** (the iGPU gfx1036 is probed first). `JIT=2` on gfx1201 for non-power-of-two widths.
- tinygrad + AM driver patched locally (`/home/bryce/src/tinygrad`: post-unload PMFW recovery; **6bfc56b0** quiesce + config-space poll
  before mode1 reset: a killed AM session no longer wedges the box). If `PermissionError` on the PCI enable file:
  `/home/bryce/src/tinygrad/extra/amdpci/setup_python_cap.sh`.
- **Long GPU work runs as `systemd-run --user` transient units** (own cgroup, own log), absolute paths, `--property=WorkingDirectory=`,
  serialized on `flock .cache/gpu.lock`. Never kill a running GPU job (kill by PID if ever, never `pkill -f` a pattern).
- TinyJit: zero-gather one-hot CE (`target == arange`), no `Tensor.gather` in JIT on gfx1201; `scores.clip`; assign-in-place buffers.
- Precompute states to a disk-backed memmap, never a giant RAM array. `.venv/bin/python3` (system python lacks numpy).
- Run worktrees for parallel jobs: `git worktree add --detach /home/bryce/mycelium-runs/<name>` + symlink `.cache` to the main checkout.

# Wave V3 — Clocks + Lens: the headroom census (pinned before any read, 2026-12-12)

**Source:** Bryce 12-12, "the two clocks prime and log 10 geared are important as are the lens to focus attention"; word given ("your choice").
Definitions from `docs/WAVE_V3_BLUEPRINT.md` §2: the PRIME clock stamps *when* (coprime gears 3·5·7·11·13, carry-free); the LOG-10 clock
sets *how deep* (tree altitude, roots slow → leaves fast across breaths); the LENS focuses attention on the active clause.

## 0. What is banked
- S3-A (the chassis WITH a clock subspace: geometric periods 3–72 on sentence/step ticks + role phases) vs S3-Ctrl, TEST:
  step_all 0.1898 / 0.1880 vs 0.1921 / 0.2009; step_ptr 0.2474 / 0.2398 vs 0.2421 / 0.2509. **The geometric clock bought nothing.**
  A FAIL closes a form, not the line; but under the HEADROOM COROLLARY the next build waits on a measurement of where the errors live.
- The GSM8K pointer wall: right op, wrong numbers (U1M0). The silhouette (§8 of V3_SILHOUETTE_PREREG) moved it +1.5 pts.

## 1. The census (zero-GPU, banked TEST predictions of S3-Ctrl 2026 / 2027; `scripts/eval_wave_v3_clocks_lens_census.py`)
Every WRONG operand pick (pred operand not in the gold set), steps aligned by index k, both operands, read twice: all steps and U=1 steps.
Each wrong pick lands in exactly one class (first match wins):
- **SWAP** — a text pick that is the gold of the SAME step's other operand (role error).
- **ADDRESS** — a text pick that is a gold operand of ANOTHER step of the same item (right number, wrong step: *when* = the prime clock's job).
- **FOCUS** — any other text pick in a sentence that holds none of this operand's gold text options (wrong clause: the lens's job).
- **NEAR** — any other text pick in a gold sentence (right clause, wrong number).
- **SOURCE** — wrong source type or wrong prior-step/const reference (incl. gold text but picked s/c, gold s/c but picked text).

## 2. Predictions (must hold on both seeds)
- P1: ADDRESS is the largest text class, ≥ 0.35 of wrong picks (U=1 read).
- P2: FOCUS ≤ 0.25 of wrong picks (U=1 read).
- P3: SOURCE ≥ 0.25 (step references are hard at k ≥ 1).

## 3. Fire rule (what the census decides; the build is pinned separately, before its own run)
- ADDRESS largest (≥ FOCUS + 0.10 on both seeds) → the next form is the **PRIME CLOCK on the step address** (coprime gears stamping
  steps and the numbers they consume, replacing the geometric clock), MLP-free in the decoder road.
- FOCUS largest (≥ ADDRESS + 0.10) → the next form is the **LENS** (sentence-gated pointer attention: the step first picks a clause, then a
  number inside it; the silhouette at the reader is its classifier).
- Otherwise (within 0.10) → both are named; the lens goes first (it touches every operand; the clock only the multi-step ones).
- SOURCE largest → neither: the wall is the step-reference road; reported, the board decides.
- The LOG-10 clock has no lever in this decoder (single altitude, no tree); it waits for the BT's tree road. Stated, not tested here.

## 4. Scope fences
TEST split, 1,012 items, two seeds of one chassis (carries MLPs — diagnostic, per the §7 disclosure of V3_SILHOUETTE_PREREG).
A census of errors, not a claim of cure: the class shares bound what an oracle organ could buy, never what a trained one will.

## 5. Verdict (2026-12-12 12:32; `docs/artifacts/wave_v3_clocks_lens_census.json`): **P1 FAIL, P2 PASS, P3 PASS → fire rule: SOURCE largest → neither organ; the board decides**

| class (U=1, share of wrong picks) | S3-Ctrl 2026 | S3-Ctrl 2027 | S3-A 2026 / 2027 | S3-Sil 2026 / 2027 |
|---|---|---|---|---|
| SOURCE | **0.572** | **0.556** | 0.584 / 0.582 | 0.583 / 0.575 |
| ADDRESS | 0.269 | 0.274 | 0.259 / 0.275 | 0.253 / 0.253 |
| SWAP | 0.139 | 0.149 | 0.134 / 0.123 | 0.145 / 0.154 |
| FOCUS | 0.013 | 0.013 | 0.017 / 0.012 | 0.014 / 0.014 |
| NEAR | 0.006 | 0.008 | 0.006 / 0.008 | 0.005 / 0.004 |
(wrong 1857 / 4164 and 1792 / 4132 operands on the Ctrl seeds; the "all steps" read agrees to ±0.04.)
- **P1 FAIL**: ADDRESS is the largest TEXT class but 0.27 < 0.35. **P2 PASS**: FOCUS 0.013. **P3 PASS**: SOURCE 0.56–0.57.
- **The lens (clause focus) has no headroom here**: a wrong-clause pick is 1.3% of errors; wrong number inside the right clause 0.7%.
  The model already finds the right clause; it does not know WHICH VALUE (fresh number vs earlier result, which earlier result).
- **Beyond the pin, reported (`docs/artifacts/wave_v3_clocks_lens_source_split.json`, U=1 SOURCE, Ctrl seeds):** gold text → picked a prior
  step 0.345 / 0.344; gold prior step → picked text 0.277 / 0.282; gold prior step → wrong prior step 0.201 / 0.193 (+ t+s cases 0.036 / 0.040);
  constant cases ~0.13. SOURCE sits at k ≥ 1 (k=0: 59 / 57 of ~1,000).
- **READ:** about three quarters of the wrong picks are DATAFLOW errors: ADDRESS (a number another step consumes) + text↔step confusion +
  wrong prior step ≈ 0.27 + 0.36 + 0.13. The wall is the wiring between steps (which result feeds which step), not focus and not a
  missing timestamp (S3-A already carries step ticks: parity). Consistent with the GRAPH-ROUTING RULING (11-14: the placebo = EDGES).

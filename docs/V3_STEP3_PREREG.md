# Mycelium Wave V3 Step 3B — Pre-Registration (Implicit-Order & Anaphora Deduction + Exact Integer Execution + Non-Oracle Certification)

**Status:** **DRAFT FOR AUDIT (No Step 3 code or GPU runs yet — awaiting Bryce's word + Claude/Neon review).**  
**Pinned Date:** 2026-12-11 · **Branch:** `wave-v3`.  
**Authors:** Bryce (architect & the word) · Claude (audit, cheap-baseline & non-oracle panel rulings) · Gemini (formalization & R9700 implementation) · Neon (strategic synthesis).  
**Base:** Wave V3 Step 2 (`docs/V3_STEP2_PREREG.md` §5 corrected non-oracle audit: `100%` ID / `OOD-2` / `OOD-3`, `77.75% / 87.12%` single-view `OOD-1`, `99.90% / 99.91%` non-oracle 5-surface-view precision, `100.00%` `0/4,114` FA on 2-model × 3-style panel).  
**Rule:** all bars and guards are read at **final training step only**, across **two independent seeds (`seed=2026` and `seed=2027`)**, plus an architectural diversity model (`seed=2028`) for the non-oracle cross-model panel. Peaks don't count. Bars do not bend after the read.

---

## 0. Strategic Choice, Cheap-Baseline Ruling & Zero-Oracle Law

1. **Why Step 3 is Option B (Implicit Order, Anaphora, Distractors, Real Integers):**
   - Step 2 proved deduction over explicit step-lead templates (`"first ... next ... finally ..."`), where `OOD-2`/`OOD-3` hit `100%` trivially and single-view `OOD-1` exposed a `77.75% / 87.12%` (`9.37-pt` variance) linguistic wall.
   - The real wall on the road to GSM8K is **deducing computation DAGs when surface sentence order does NOT match execution order**, step leads are removed, intermediate values are referenced by **anaphora** (`"it"`, `"that"`, `"the total"`, `"the difference"`, `"the remainder"`), and **distractor numbers** are embedded in narrative text.
2. **Why Juliet Uses Exact Symbolic Integer Execution (and CRT Wave Arithmetic Is Parked):**
   - Per `"neural proposes, symbolic disposes"` and the June 20 cheap-baseline law: because Romeo trains on structured DAG/step supervision, **zero gradients flow through arithmetic execution**. Rebuilding integer `ADD / SUB / MUL / DIV / COMPARE` in multi-prime CRT waves right now would be an expensive reimplementation of Python `int` with no gradient job.
   - **Ticket back for Differentiable Wave Arithmetic:** CRT / differentiable wave execution returns **strictly when** we drop per-step wiring supervision and train Romeo from **final scalar answers alone** (where symbolic execution blocks gradients).
   - **Crowded-bus active eviction (`D=64, K≥8`) and all other parked whiteboard items** (5-couple square dance, 2 tables, bench couple, sawtooth + Kuramoto, 2FA handshake, 64-dim Pilot) remain **parked** per the mandatory-road law until a measured Step 3 failure gives one of them a concrete job and a cutoff test.
3. **Zero-Oracle Certification Law (Non-Negotiable from Day 1):**
   - **Never** generate test-time evaluation views from `gold_steps` or `gold_y`.
   - Every certification panel view MUST be computable strictly from the **single raw test string** (`surface_views(raw_text: str)`) OR come from **independent models running on that exact same single raw test string** (`cross-model panel`). An automated unit test enforces that the panel evaluator's signature never receives `gold_steps`.

---

## 1. Task, Grammar & Execution Contract (`mycelium/wave_v3/`)

### 1.1 Phase 3B.1 — Implicit-Order & Anaphora Integer Deduction (`implicit_data.py`)
- **Context with Embedded Integer Quantities & Distractors:**
  - Each problem opens with `K ∈ {4, 5, 6}` named entity-value facts in training (and **`K ∈ {7, 8}` zero-shot in `OOD-2`**!) with positive integer values (e.g., `"Alice has 14 apples, Bob has 9, Cara has 6, Dan has 11, and Eva has 3."`).
  - Only `3` or `4` entities are used in the expression; the remaining `1–5` entities are **pure distractors**.
  - **Entity-value separation (clean tokenization):** A deterministic surface parser extracts `(entity_slot_id, int_value)` pairs from the raw text into the `SharedWaveBus` / integer register table and replaces literal numbers in the text with slot markers (`<VAL_0>..<VAL_7>`), so Romeo never wastes capacity memorizing 4-digit integer tokens and **surface counterfactual number/entity swaps are 100% computable at test time!**
- **Zero Explicit Step Leads + 3 Challenging Syntactic Structures (Depth 2 & Depth 3):**
  1. **Nested Reverse-Order Clauses (Surface Order ≠ Execution Order!):**
     - e.g., `"Multiply Bob's amount by the sum of Alice's and Cara's."` → Step 0 MUST be `ADD(Alice, Cara) -> r0`, Step 1 `MUL(Bob, r0)` (even though `"Multiply Bob"` appears *before* `"sum of Alice and Cara"` in the text!).
     - e.g., `"Subtract Dan's share from the product of Alice and Bob."` → Step 0 `MUL(Alice, Bob) -> r0`, Step 1 `SUB(r0, Dan)`.
     - e.g., `"Divide the difference between Alice and Cara by Eva."` → Step 0 `SUB(Alice, Cara) -> r0`, Step 1 `DIV(r0, Eva)`.
  2. **Multi-Clause Narrative with Implicit Anaphora (No `"first/next/finally"`):**
     - e.g., `"Combine Alice and Bob, take Dan away from it, and split the result evenly among Eva's groups."`
     - Anaphora vocabulary: `"it"`, `"that"`, `"the result"`, `"the total"`, `"the sum"`, `"the difference"`, `"the product"`, `"the quotient"`, `"that amount"`.
  3. **Fork-Join with Disambiguated Anaphora:**
     - e.g., `"Add Alice and Bob, multiply Cara and Dan, and subtract the product from the sum."` → Romeo must bind `"the sum"` → `r0` and `"the product"` → `r1` by semantic type, not fixed `"part one"`/`"part two"` tags!
- **Operators (`4` real integer ops, `2` non-commutative):**
  - `ADD(a, b) = a + b`
  - `SUB(a, b) = a - b` (active & passive-inverted phrasings)
  - `MUL(a, b) = a * b`
  - `DIV(a, b) = a // b` (**exact integer division only**: Juliet rejects `b == 0` or `a % b != 0` as a hard symbolic proof failure! Generator ensures all gold problems have exact integer quotients with `b > 0`.)

### 1.2 Romeo (Iterative Breath-by-Breath Binder) & Juliet (Exact Symbolic Integer Executor)
- **Romeo (`RomeoIter`, `~150k` params, pure tinygrad, zero `Tensor.gather`):**
  - 3-layer Pre-Norm Transformer encoder (`d_model=64, n_heads=4, d_ff=192`) over the tokenized description (with slot-index markers).
  - **Iterative Breath Decoder (`t = 0, 1, 2`):** At breath `t`, query `q_t` attends over both the encoded description AND the already-emitted previous step summaries `(op_{<t}, lhs_{<t}, rhs_{<t})`, predicting `(op_t ∈ {ADD, SUB, MUL, DIV, NOP}, lhs_t ∈ {0..7, r0, r1}, rhs_t ∈ {0..7, r0, r1})`.
  - **Architectural Diversity Twin (`RomeoConvAttn`, `~150k` params, `seed=2028`):** Replaces layer 1 self-attention with multi-scale depthwise 1D convolutions (`kernel ∈ {3, 5}`) + gated residual before cross-attention, providing genuine inductive-bias diversity for the cross-model panel (V1 `cert-v2`).
  - **Stability Regularization (targeting Step 2's `9.4-pt` `OOD-1` seed gap):** Token-level span/word dropout (`p=0.10`), entity-slot index permutation augmentation during training (so slot indices `0..7` are symmetry-equivariant!), and light label smoothing (`0.02`) + cosine LR with warmup.
- **Juliet (Exact Symbolic Integer Executor + Hard Validity Ratchet):**
  - Executes each predicted step `t` in exact Python `int` arithmetic.
  - **Hard Proof Check per Step:** Rejects invalid register forward references (`r0` read before step 0), division by zero (`b == 0`), and non-exact division (`a % b != 0`) → emits `INVALID` token so broken wirings NEVER pass certification!
  - **Functional Equivalence Grading (Counterfactual Integer Probes):**
    - A predicted DAG $\hat{G}$ is scored **CORRECT** iff it produces the exact same integer output as gold $G$ on the problem's stated numbers **AND** on **16 counterfactual integer assignments** drawn from the problem's valid integer domain (crediting `a + b ≡ b + a`, `(a + b) - c ≡ (a - c) + b`, and equivalent fork-join step orderings `(s0, s1) ↔ (s1, s0)`!).

---

## 2. Strictly Non-Oracle Certification Panels (`CLAUDE.md §9`)

Zero access to `gold_steps` or `gold_y`. Every panel takes ONLY the single raw test string `raw_text`:
- **Panel A (Cross-Model 3/3 Landscape Panel):** `M1 (RomeoIter 2026)` + `M2 (RomeoIter 2027)` + `M3 (RomeoConvAttn 2028)` running on the **EXACT SAME single raw test string**. Certifies iff all 3 models produce functionally equivalent valid DAGs across 16 counterfactual probes.
- **Panel B (Surface Entity-Renaming Invariance, 1 Model × 4 Views):** Computed strictly from `raw_text` by deterministically permuting entity names (e.g., `Alice/Bob/...` → 4 disjoint name sets) and remapping predicted slot pointers back to canonical entity IDs. Tests whether a single model's parse is invariant to surface entity identity.
- **Panel C (Combined Non-Oracle Panel: 3 Models × 2 Surface Entity Permutations = 6/6 Unanimity):** Combines model/architecture diversity (`M1, M2, M3`) with surface entity-renaming invariance on `raw_text` alone.

---

## 3. Splits & Experimental Arms

### Strictly Held-Out Evaluation Splits (Single Raw Input String Per Problem — Zero Oracle Views)
1. **ID (`val_id`, `n=1,000`):** Seen phrasing templates, `K ∈ {4, 5, 6}` entities, seen nested/anaphora compositions, fresh integer values.
2. **OOD-1 Unseen Phrasings & Passive/Nested Templates (`n=1,000`):** Strictly held-out phrasing templates (100% in-vocabulary words!) across nested clauses, passive `SUB`, passive `DIV`, and anaphora clauses.
3. **OOD-2 Unseen Distractor Scaling (`K=7, 8` entities) & Unseen Anaphora Chains (`n=1,000`):** Zero-shot `7` or `8` named entities (`3–5` distractors, never seen in `train`'s `K ∈ {4, 5, 6}`!).
4. **OOD-3 Unseen Nested `(outer_op, inner_op)` & Fork-Join Combinations (`n=1,000`):** Held-out operator compositions (e.g., `DIV` over nested `SUB`, `MUL` over nested `SUB`, `SUB` of Fork-Join `(MUL, ADD)`) completely excluded from training.

### Arms
| Arm | Architecture | Params | Role |
|---|---|---:|---|
| **S3-Single (`RomeoIter`, seeds `2026`, `2027`)** | 3-layer Transformer + Iterative Breath Decoder + Juliet Exact Int Executor | `~150k` | Primary single-view accuracy & seed-stability measurement |
| **S3-Arch (`RomeoConvAttn`, seed `2028`)** | Conv+Attention Hybrid Encoder + Iterative Breath Decoder | `~150k` | Architectural diversity member for Non-Oracle Panels A & C |
| **S3-Panel-A / B / C** | Non-oracle certification panels (3-model / 1-model×4-entity / 3-model×2-entity) | `150k / 450k` | Zero-oracle test-time certification (`§9` bridge) |
| **S3-Flat (seeds `2026`, `2027`)** | Matched-param `~150k` flat encoder + digit-by-digit integer readout (no wiring, no Juliet) | `~150k` | Shortcut audit & factored-execution control |
| **Phase 3B.2 (Gated — NOT run until 3B.1 passes)** | GSM8K with intermediate gold steps & counterfactual number-substitution grading | — | North-star natural-language bridge |

---

## 4. Pinned Pass Bars & Kill Rules (Final Step Only, BOTH Seeds `2026` & `2027`)

| Bar | Suite / Metric | **Pass Target (BOTH seeds)** |
|---|---|---:|
| **G1: Single-View ID Functional Equiv.** | `S3-Single` on `val_id` (raw single string, NO panel) | **≥ 95.0%** |
| **G2: Single-View OOD-1 Unseen Phrasings** | `S3-Single` on `ood_1` (raw single string, NO panel) | **≥ 85.0%** |
| **G3: Single-View Seed Stability Guard** | `|G2(seed 2026) - G2(seed 2027)|` on `ood_1` | **≤ 4.0 pts** (closes Step 2's `9.4-pt` gap) |
| **G4: Single-View OOD-2 Distractor Scaling (`K=7, 8`)** | `S3-Single` zero-shot on `K=7, 8` entities + unseen anaphora | **≥ 85.0%** |
| **G5: Single-View OOD-3 Unseen Nested/Fork Ops** | `S3-Single` on held-out `(outer, inner)` op compositions | **≥ 85.0%** |
| **G6: Non-Oracle Panel Certification (`§9`)** | Combined OOD (`n=3,000`) unanimous prec & cov (Panel A or C, ZERO oracle) | **Precision ≥ 99.0%** AND **Coverage ≥ 70.0%** |
| **G7: Non-Oracle Panel Cutoff Lift** | Combined OOD panel prec vs `S3-Single` acc AND `OOD-1` `Cov@99%` lift | **Prec ≥ `S3-Single` + 3.0 pts (≥ 99%)** AND **`OOD-1` `Cov@99%` ≥ +15.0 pts** |

**Kill / Diagnosis Rules (Do Not Bend):**
1. **Zero-Oracle Audit Guard:** Automated unit test asserts `eval_nonoracle_panel` never receives `gold_steps` or `gold_y`. Any breach invalidates the run immediately.
2. **Stability Kill (`G3`):** If `|G2(2026) - G2(2027)| > 4.0 pts`, halt before GSM8K and diagnose lexical variance (attention entropy, dropout, slot-permutation coverage).
3. **Correlated Panel Failure (`G6`):** If Panel A (3-model, single string) falls below `99.0%` precision while Panel C (3-model × entity-swap) passes, record that architecture diversity alone is insufficient and entity-renaming invariance is mandatory.
4. **Juliet Validity Guard:** If Juliet's hard validity ratchet (`div-by-0`, non-integer `DIV`, forward-ref) rejects `> 5%` of `val_id` predictions, inspect `DIV` operand-order binding before any OOD claim.
5. **Flat Shortcut Guard:** If `S3-Flat` exceeds `25%` exact integer match on `OOD-2` / `OOD-3`, audit the dataset for unintended integer-range shortcuts.
6. **Phase 3B.2 Gate:** GSM8K integration opens **only** after Phase 3B.1 clears `G1–G7` on both seeds.

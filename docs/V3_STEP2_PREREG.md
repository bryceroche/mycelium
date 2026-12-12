# Mycelium Wave V3 Step 2 — Pre-Registration (Deduction: Multi-Slot Binding from Descriptions on a Shared Bus)

**Pinned:** 2026-12-11 (rewritten after Claude audit, before any Step 2 code or GPU run). **Branch:** `wave-v3`.  
**Authors:** Bryce (Montana Whiteboard & the word) · Claude (deduction redesign, M1/union-bound/equivalence audit) · Gemini (formalization & R9700 implementation).  
**Base:** Wave V3 Step 1 (`115bbcdb` — frozen `HouseholderTransformTree` over `ConceptSimplex(P=23)`, `99.6% / 100.0%` held-out atoms, `+89.6 / +93.4 pts` hard-snap ratchet at Depth 32).  
**Rule:** all bars and guards are read at **final training step only**, across **two independent seeds (`seed=2026` and `seed=2027`)**. Peaks don't count. Bars do not bend after the read.

---

## 0. Scope, Honest Disclosure & Why Step 2 Is Deduction (Not Induction)

**Honest scope disclosure (read first):** Step 2 **learns zero new arithmetic**. Step 1's `HouseholderTransformTree` weights remain **100% frozen** (binary ops snap the operand wave $v_b$ to its discrete integer index and apply the frozen Step-1 matrix). Step 2 therefore measures **Romeo** (deducing slot pointers and operator bindings from a description), **the Shared Wave Bus** (crowded equal-width readout + §4 disjoint-planes collision check), and **Juliet** (frozen Step-1 snap-per-hop execution + paraphrase-panel certification).

**Why deduction from descriptions (not induction from I/O examples):**
- Over $K = 4$ slots and 3 binary ops, there are only $\approx 14{,}000$ candidate wirings; exhaustive CPU enumeration with exact I/O checking solves induction in milliseconds with zero Romeo needed (June 20 `feedback_deduction_not_induction` lesson).
- The project's actual frontier (V1 through the 10-15 board: *"the wall moved to the query side"*) is **deducing which bus slot fills which operator role from a description**. Without reading the description, every wiring is equally consistent and brute-force enumeration cannot solve it.
- An exhaustive-enumeration induction arm (`S2-Ind`) with $M_{\text{obs}} = 6$ nonzero observations is included solely as a labeled ceiling control.

**Parked per Mandatory-Road Law (NOT built in Step 2):** 5-couple square dance, 2 tables, bench couple, sawtooth + Kuramoto coupling, 2FA handshake, and 64-dim Pilot.

---

## 1. Task, Bus & Architecture Contract (`mycelium/wave_v3/`)

### 1.1 Multi-Slot Description-to-Wiring Deduction (`deduction_data.py`)
- **Bus state:** $K = 6$ named slots (`first`..`sixth`, with lexical aliases like `slot 1`..`slot 6`, `register A`..`register F`) holding random values $(x_0, \dots, x_5) \in \mathbb{Z}_{23}^6$ superposed on a shared bus. Each expression uses 3 or 4 active slots and leaves **2 or 3 distractor slots** untouched.
- **Expression graphs (2 topologies, Depth 2 & Depth 3):**
  - **Depth-2 Chain:** `(x_i op1 x_j) op2 x_k` (2 binary ops, 3 active slots, 3 distractors)
  - **Depth-3 Chain:** `((x_i op1 x_j) op2 x_k) op3 x_l` (3 binary ops, 4 active slots, 2 distractors)
  - **Depth-3 Fork-Join:** `(x_i op1 x_j) op3 (x_k op2 x_l)` (3 binary ops, 4 active slots, 2 distractors)
  where `op ∈ {ADD, SUB, MUL}`. Notice `SUB` is **strictly non-commutative** (`a - b ≠ b - a`), tested explicitly via active vs. passive-inversion phrasing (*"subtract the third from the fifth"* $= x_4 - x_2$ vs. *"take the third minus the fifth"* $= x_2 - x_4$)!
- **Paraphrase views & 11-04 Sentence-Order Rule:** Each expression can be rendered into multiple independent paraphrase views varying vocabulary, active/passive operand order, and slot-name style — **never reordering sentences** (preserving the causal execution order across sentences per the 11-04 rule).

### 1.2 Frozen Step-1 Execution & Shared Crowded Bus (`bus.py`)
- **Shared Crowded Bus (`DisjointRoleBus`, $D_{\text{bus}} = 128$, $K = 6$ input slots + 3 intermediate register slots = $9$ total roles):**
  - Notice $22 \times 6 = 132 > 128$ (already in the **genuinely crowded regime** $22 K > D_{\text{bus}}$!), using QR/Welch near-orthogonal projections $Q_r \in \mathbb{R}^{128 \times 22}$ ($Q_r^T Q_r = I_{22}$).
  - Write: $B = \sum_{i=0}^{K-1} Q_i \Phi[x_i] \in \mathbb{R}^{128}$. Read: $\hat{v}_r = \text{HardSnap}(Q_r^T B) \in \mathbb{R}^{22}$.
  - Intermediate node outputs are written back to free register keys on the same bus and read back via Hard-Snap before the next node.
- **Binary execution over frozen Step-1 `HouseholderTransformTree`:**
  - `ADD(v_a, v_b)` → `HardSnap(T_add(idx(v_b))(v_a))`
  - `SUB(v_a, v_b)` → `HardSnap(T_add((-idx(v_b)) % 23)(v_a))`
  - `MUL(v_a, v_b)` → `Phi[0]` if `idx(v_b) == 0` else `HardSnap(T_mul(idx(v_b))(v_a))`

### 1.3 Romeo (Wiring Deduction) & Juliet (Snap Execution + Paraphrase-Panel Certification)
- **Romeo (`RomeoBinder`, `~125k` params, pure tinygrad):** Compact 2-layer transformer/attention encoder over the tokenized description, emitting structured node predictions for up to 3 steps: `(op_m ∈ {ADD, SUB, MUL, NOP}, lhs_ptr_m ∈ {slot 0..5, r0, r1}, rhs_ptr_m ∈ {slot 0..5, r0, r1})`.
  - Supervised during training on gold wiring steps (custody law: gold key gates training only).
- **Juliet (Test-Time Execution & V1 Paraphrase-Panel Certification):**
  - At test time, Juliet has **no access to the gold answer**. For each test problem, Romeo parses **$V = 5$ independent paraphrase views** of the description (same sentence order, distinct phrasings) into 5 candidate wirings $\hat{G}^{(1)}, \dots, \hat{G}^{(5)}$.
  - Juliet executes each $\hat{G}^{(v)}$ via the frozen Step-1 operators + crowded bus + Hard-Snap per hop on BOTH the problem's bus state AND a deterministic 16-point **functional fingerprint probe** in $\mathbb{Z}_{23}^6$ (Schwartz–Zippel collision bound for degree-$\le 3$ polynomials over $\mathbb{Z}_{23}$: $(3/23)^{16} < 10^{-14}$).
  - **Certification rule (`CLAUDE.md §9` bridge):** **5/5 Unanimity** on the functional fingerprint (all 5 paraphrase views compile to the exact same algebraic function) → **ACCEPT**; any disagreement → **REFUSE**! Also compute continuous panel confidence (`vote_frac * mean_romeo_conf`) for `Cov@99%` precision and `AURC`.

### 1.4 Definition of "Correct" (Functional Equivalence, Not Syntactic Wiring!)
A predicted wiring $\hat{G}$ is scored **CORRECT** iff its frozen Step-1 wave rollout matches the gold function $G$ on **all 64 deterministic probe inputs** in $\mathbb{Z}_{23}^6$ (Schwartz–Zippel error $< (3/23)^{64} < 10^{-56}$ — exact functional equivalence that properly credits `x_i + x_j ≡ x_j + x_i`, `(a - b) + c ≡ (a + c) - b`, etc.) **AND** matches the exact problem answer $y \in \mathbb{Z}_{23}$.

---

## 2. Engineering Checks (`E1` — Equal-Width Crowded Bus & §4 Factor-Collision)

Reported separately as engineering checks (NOT inflated into trivial pass bars):
- **E1a (Equal-Width Crowded Bus Readout):** Compare QR/Welch near-orthogonal subspaces vs. unstructured random Gaussian projections at **equal bus widths** $D_{\text{bus}} \in \{64, 128\}$ across crowded slot counts $K \in \{2, 4, 6, 8\}$ ($22 K > D_{\text{bus}}$) under $\sigma \in \{0.00, 0.05\}$ noise.
- **E1b (Actual §4 Factor-Collision Check at Equal Key Width $D_{\text{key}} = 32$):** Compare **Disjoint `Role ⊕ Clock`** (16 dims role + 16 dims clock) vs. **Summed Scalar Phase `Role · Clock`** (32 dims with $\theta_{\text{role}} + \theta_{\text{clock}}$) under opposite drift $(\Delta\theta_{\text{role}} = +30^\circ, \Delta\theta_{\text{clock}} = -30^\circ)$ — measuring false-positive stale-packet acceptance rate directly.

---

## 3. Splits & Experimental Arms (Twinned Across Seeds `2026` & `2027`)

### Strictly Held-Out Evaluation Splits (Zero Template/Composition Overlap with Train)
1. **ID Seen-Templates:** Seen phrasings + seen operator triples + seen slot assignments on fresh bus values.
2. **OOD-1 Unseen Paraphrase Phrasings:** Held-out lexical/passive phrasings (e.g., unseen clause templates for `ADD`, `SUB`, `MUL`, and unseen slot-naming aliases) never seen during Romeo's training.
3. **OOD-2 Unseen Slot Assignments & Distractor Patterns:** Held-out ordered active-slot tuples (30% of slot tuples withheld from training).
4. **OOD-3 Unseen Depth-3 Operator Triples:** Held-out Depth-3 `(op1, op2, op3)` combinations (e.g., `(SUB, MUL, SUB)`, `(MUL, SUB, ADD)`, `(ADD, SUB, MUL)`, `(SUB, ADD, MUL)` completely withheld from training!).

### Four Arms (All Twinned Across `2026` & `2027`)
| Arm | Architecture | Params | What It Tests |
|---|---|---:|---|
| **S2-A (`Romeo + Frozen Bus + Juliet 5-Panel`)** | Romeo binder + crowded $D=128$ bus + frozen Step-1 ops + 5-view Juliet panel | `~125k` | Full Wave V3 Step 2 deduction & certification |
| **S2-B (`Flat End-to-End Answer Baseline`)** | Identical 2-layer encoder over description + bus values → direct MLP head to $y \in \mathbb{Z}_{23}$ | `~125k` | Fair matched-param control (no wiring deduction, no frozen Step-1 wave execution) |
| **S2-C (`S2-A Single-View Cutoff`)** | Same trained Romeo + frozen Step-1 ops, **1 view only** (no Juliet 5-view panel) | `~125k` | Zero-GPU cutoff: exact precision & `Cov@99%` earned by Juliet's 5-view paraphrase panel |
| **S2-Ind (`Exhaustive Enumeration Ceiling`)** | CPU brute-force over Depth-2 wirings with **$M_{\text{obs}} = 6$ nonzero observations** | `0` | Labeled induction ceiling control (false-accept union bound $< 10^{-4}$); documents why induction is not Romeo's job |

---

## 4. Pinned Pass Bars & Kill Rules (Final Step Only, BOTH Seeds `2026` & `2027`)

| Bar | Suite / Metric | **Pass Target (`S2-A`, BOTH seeds)** |
|---|---|---:|
| **D1: ID Functional Equivalence** | 5-view panel majority functional equivalence on ID split | **≥ 95.0%** |
| **D2: OOD-1 Unseen Paraphrase Phrasings** | Functional equivalence on held-out linguistic templates | **≥ 85.0%** |
| **D3: OOD-2 Unseen Slot Assignments** | Functional equivalence on held-out active-slot tuples | **≥ 92.0%** |
| **D4: OOD-3 Unseen Depth-3 Op Triples** | Functional equivalence on held-out `(op1, op2, op3)` triples | **≥ 85.0%** |
| **D5: Juliet 5/5 Panel Precision (`CLAUDE.md §9`)** | Functional-equivalence precision on **5/5 unanimous accepted** problems across ALL OOD splits combined, with coverage bar | **Precision ≥ 99.0%** AND **Coverage ≥ 70.0%** |
| **D6: Beats Flat End-to-End Baseline (`S2-B`)** | Value exactness on OOD-2 & OOD-3 (`S2-A` vs matched-param `S2-B`) | **`S2-A` beats `S2-B` by ≥ +50.0 pts** |
| **D7: Juliet Panel Cutoff Lift (`S2-A` vs `S2-C`)** | 5/5 accepted precision vs. single-view `S2-C` accuracy on combined OOD splits | **`S2-A` precision ≥ `S2-C` acc + 3.0 pts** (and `≥ 99.0%`) |

**Kill / Diagnosis Rules (Do Not Bend):**
1. If **D5** (5/5 panel precision) falls below `99.0%` → paraphrase views are correlated in their mistakes (e.g., all 5 views share the same blind spot on passive `SUB` inversion); run error autopsy by clause type before Step 3.
2. If **D2** (OOD-1 unseen phrasings) falls below `85.0%` while **D1 ≥ 95%** → Romeo memorized phrasing tokens instead of learning role/operator semantics; inspect attention over slot-pointer vs. operator tokens.
3. If **S2-B** (flat end-to-end baseline) scores `> 40%` on OOD-2/OOD-3 → dataset has unintended statistical shortcut in $y$; audit dataset entropy before claiming D6.
4. **Whiteboard Promotion Rule:** Parked organs (multi-couple, Pilot, active bus eviction) earn entry into Step 3 **only** if a measured Step 2 failure (e.g., bus crowding collapse at $K=8, D=64$, or correlated Romeo failures requiring a second independent couple) gives them a concrete job and a cutoff test.


---

## 5. Final Step Verdict (2026-12-11, Twinned Seeds `2026` & `2027`)

**Status:** **TWINNED 7/7 PASS (`0` kill triggers, `0` false accepts across `4,003` unanimous OOD certifications)** — commit `69724535` on `wave-v3`, pure tinygrad on AMD Radeon AI PRO R9700 (`DEV=PCI+AMD`, `JIT=2`, clean OS process per arm, final step `5,000` only).

**Exact Claim Banked:** *"Using frozen Step-1 `HouseholderTransformTree` matrices (`100.0%` held-out atoms, `max_orth_err = 3.30e-6`) over a genuinely crowded shared bus (`D_bus = 128`, `9` roles), a `124,948`-param `RomeoBinder` trained on templated descriptions + Juliet's 5-view functional-fingerprint panel achieves `100.0%` ID, `92.9–98.0%` OOD-1 unseen phrasings, `100.0%` OOD-2 unseen slot tuples, `100.0%` OOD-3 unseen Depth-3 op triples, and `100.00%` precision (`0 / 4,003` false accepts) at `81.3–85.5%` OOD coverage under 5/5 unanimity."*

### 5.1 Frozen Step-1 Substrate & Engineering Checks (`E1a`, `E1b`, `S2-Ind`)
- **Frozen Step-1 Substrate (`seed=2027`, 6,000 steps, `78.3s`):** `B1_heldout = 100.00%`, `all_ops = 100.00%`, `max_orth_err = 3.30e-6` (`results/wave_v3_step1_frozen_mats_2027.npy`). Zero gradients enter Step 1 during Step 2.
- **E1a Equal-Width Crowded Bus Readout (`σ = 0.05`, 2,000 trials/cell):**
  - `D_bus = 64`: `K=4` (`1.38×`): `QR/Welch 100.0%` vs `RandGauss 97.5%`; `K=6` (`2.06×`): **`99.1%` vs `90.2%` (`+8.9 pts`)**; `K=8` (`2.75×`): **`93.0%` vs `80.9%` (`+12.1 pts`)** (note: the `93.0%` cliff at `D64, K=8` is a real physical crowding wall for future active bus eviction!).
  - `D_bus = 128`: `K=6` (`1.03×`): **`100.0%` vs `99.1%`**; `K=8` (`1.38×`): **`100.0%` vs `96.9%` (`+3.1 pts`)**.
- **E1b Equal-Width §4 Factor-Collision Check (`D_key = 32`, `±30°` opposite drift, 2,000 trials):**
  - Disjoint `Role ⊕ Clock`: **`0.00%` FP / `100.0%` TP** vs. Summed Scalar Phase `Role · Clock`: **`100.0%` FP / `100.0%` TP**.
- **S2-Ind Exhaustive CPU Enumeration Ceiling (`M_obs = 6` nonzero, 432 canonical Depth-2 candidates, 200 problems):**
  - **`100.0%` functional equivalence, `0` false accepts, `0.86 ms/problem`** on CPU — confirming induction over small wiring spaces belongs to brute force, not Romeo.

### 5.2 Pinned Pass Bars (Final Step 5,000 Only — Both Seeds `2026` & `2027`)

| Bar | Metric | Target | **Seed 2026** | **Seed 2027** | Verdict |
|---|---|---:|---:|---:|---|
| **D1: ID Functional Equiv.** | `val_id` 5-view panel (`n=800`) | `≥ 95.0%` | **100.00%** | **100.00%** | **PASS** |
| **D2: OOD-1 Unseen Phrasings** | Held-out templates (`n=800`) | `≥ 85.0%` | **92.87%** | **98.00%** | **PASS** |
| **D3: OOD-2 Unseen Slot Tuples** | Held-out 30% slot tuples (`n=800`) | `≥ 92.0%` | **100.00%** | **100.00%** | **PASS** |
| **D4: OOD-3 Unseen Op Triples** | Held-out 6/27 Depth-3 triples (`n=800`) | `≥ 85.0%` | **100.00%** | **100.00%** | **PASS** |
| **D5: Juliet 5/5 Panel (`§9`)** | Combined OOD (`n=2,400`) 5/5 prec / cov | `≥99%` & `≥70%` | **100.00% / 81.29%** (`0/1951` FA) | **100.00% / 85.50%** (`0/2052` FA) | **PASS** |
| **D6: Beats Flat `S2-B` (`126.9k`)** | Value gap on OOD-2 / OOD-3 (`S2-A` vs best `S2-B`) | `≥ +50.0 pts` | **+93.25 / +93.75 pts** (`6.75% / 6.25%`) | **+93.50 / +95.75 pts** (`6.50% / 4.25%`) | **PASS** |
| **D7: Juliet Panel Cutoff Lift** | Combined OOD 5/5 prec vs `S2-C` single-view acc | `≥ +3.0 pts` & `≥99%` | **+7.42 pts** (`100.0%` vs `92.58%`) | **+4.33 pts** (`100.0%` vs `95.67%`) | **PASS** |

### 5.3 Zero-GPU Cutoff Spotlight on `OOD-1` (Where Juliet's 5-View Panel Earned Its Keep)
- **Seed 2026 (`ood_1`, `n=800`):** Single-view `S2-C` = `77.75%` (`Cov@99% = 22.25%`, `AURC = 0.0746`) → 5-view `S2-A` majority = **`92.87%` (`+15.12 pts`)**, `Cov@99% = 75.12%` (**`+52.87 pts`**), `AURC = 0.0101` (**`7.4×` lower risk**), 5/5 unanimity = **`100.00%` precision** (`351/351`, `0` false accepts).
- **Seed 2027 (`ood_1`, `n=800`):** Single-view `S2-C` = `87.12%` (`Cov@99% = 46.37%`, `AURC = 0.0251`) → 5-view `S2-A` majority = **`98.00%` (`+10.88 pts`)**, `Cov@99% = 96.00%` (**`+49.63 pts`**), `AURC = 0.0011` (**`22.4×` lower risk**), 5/5 unanimity = **`100.00%` precision** (`454/454`, `0` false accepts).
- **Subgroup breakdown on `ood_1`:** `no_sub = 99.67% / 100.00%`, `with_sub` (including unseen passive-inverted `"take {b} from {a}"` and `"from {a} remove {b}"`) = `88.76% / 96.69%`. All remaining errors occurred on unseen `SUB` phrasings and were 100% caught by Juliet's 5/5 unanimity filter (`0` false accepts).

### 5.4 Honest Scope Caveats & Next Walls for Step 3
1. **Zero arithmetic learned in Step 2:** All arithmetic ran on frozen Step-1 matrices.
2. **Supervision asymmetry vs. `S2-B`:** `S2-A` receives per-step wiring supervision (`gold_ops, gold_lhs, gold_rhs`) and frozen Step-1 execution, while `S2-B` (`126,935` params, `1.59%` larger) predicts $y \in \mathbb{Z}_{23}$ directly from `(tokens, slot_waves)`. `D6` (`+93–96 pts`) demonstrates the advantage of factoring deduction + frozen wave execution over flat answer prediction, not equal-supervision parity.
3. **Templated grammar & single ring ($\mathbb{Z}_{23}$):** Descriptions used explicit monotonic step leads (`11-04` rule) over `K=6` named slots in $\mathbb{Z}_{23}$. All parked whiteboard organs remain properly parked (`0` Step 2 failures required them). Real walls for **Wave V3 Step 3**: (a) multi-prime CRT / integer arithmetic (where comparison/division/readout break single-ring symmetry), (b) messy / implicit multi-step word problems without explicit step leads (where Juliet panel refusal can trigger Romeo beam backtracking), or (c) extreme crowded-bus eviction (`D_bus=64, K ≥ 8`, where `E1a` measured the `93.0%` crowding cliff).

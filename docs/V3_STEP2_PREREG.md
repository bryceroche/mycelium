# Mycelium Wave V3 Step 2 — Pre-Registration (Multi-Slot Binding on a Shared Bus)

**Pinned:** 2026-12-11, before any Wave V3 Step 2 code or GPU run. **Branch:** `wave-v3`.  
**Authors:** Bryce (Montana Whiteboard & the word) · Claude (audit & binding framing) · Gemini (formalization & draft).  
**Base:** Wave V3 Step 1 (`115bbcdb` — frozen `HouseholderTransformTree` over `ConceptSimplex(P=23)`, `99.6% / 100.0%` held-out atoms, `+89.6 / +93.4 pts` hard-snap ratchet at Depth 32 under $\sigma = 0.10$ noise).  
**Rule:** all bars and guards are read at **final training step only**, across **two independent seeds (`seed=2026` and `seed=2027`)**. Peaks don't count. Bars do not bend after the read.

---

## 0. Why Step 2 Is Multi-Slot Binding (Not Unary Sequence Discovery)

On a single value in $\mathbb{Z}_{23}$, every composition of Step 1's 68 unary operators collapses to $x \mapsto \pm(ax+b)$ (~1,000 total maps, trivially identifiable by brute force from 2 I/O pairs). Searching for a hidden unary chain on $\mathbb{Z}_{23}$ is therefore degenerate.

Step 2 makes **structure discovery** genuinely non-trivial and directly attacks the project's query-side binding wall by moving from **1 value** to **$K$ values superposed on a shared wave bus**, where the hidden structure is the **computation graph (wiring)**:
- **Which input slots** $(x_1, \dots, x_K)$ feed **which binary/unary operators**, and in **what order**?
- **How well does the shared bus preserve slot fidelity** as active slots $K$ scale up ($K = 2 \to 4 \to 8$), comparing **Disjoint Orthogonal Role-Key Subspaces** (§4 factor-collision fix) against a **Naive Flat-Phase Sum**?

**Parked per Mandatory-Road Law (NOT built in Step 2):** 5-couple square dance, 2 tables, bench couple, sawtooth + Kuramoto coupling, 2FA handshake, and 64-dim Pilot. None enter until a measured failure in Step 2 justifies them.

---

## 1. Architecture & Shared Bus Contract (`mycelium/wave_v3/bus.py` & `binding.py`)

### 1.1 Shared Multi-Slot Wave Bus (Two Bus Arms for Direct A/B Falsification)
Given $K$ slot values $(x_0, \dots, x_{K-1}) \in \mathbb{Z}_{23}^K$ encoded as Step-1 `ConceptSimplex` waves $v_i = \Phi[x_i] \in \mathbb{R}^{22}$:

1. **Arm B1 — Disjoint Orthogonal Subspace Bus (`DisjointRoleBus`, §4 fix):**
   - Each role key $r \in \{0 \dots K_{\max}-1\}$ maps $\mathbb{R}^{22}$ into an orthogonal subspace via fixed/orthonormal random projection $Q_r \in \mathbb{R}^{D_{\text{bus}} \times 22}$ ($Q_r^T Q_r = I_{22}$, $Q_r^T Q_s = 0$ for $r \neq s$ when $D_{\text{bus}} \ge 22 K_{\max}$, or Welch-bound near-orthogonal when $D_{\text{bus}} < 22 K_{\max}$, testing explicit bus crowding $D_{\text{bus}} = 128$ and $D_{\text{bus}} = 256$!).
   - **Write (Stamp & Superpose):** $B = \sum_{i=0}^{K-1} Q_{r_i} v_i \in \mathbb{R}^{D_{\text{bus}}}$.
   - **Read (Tune & Unbind + Juliet Snap):** $\hat{v}_r = \text{HardSnap}(Q_r^T B) \in \mathbb{R}^{22}$.
   - **Temporal / Intermediate Register Writes:** Intermediate node outputs $v_{\text{mid}}$ are written back to free orthogonal role keys ($r = K, K+1, \dots$) on the **same bus** — strictly separated from input slot keys so stale writes cannot collide with input slots.
2. **Arm B2 — Naive Flat-Phase Sum Bus (`FlatPhaseBus`, §4 collision control):**
   - Sums all $K$ slots into one shared 22-dim wave via scalar phase shifts / circular shift keys without disjoint subspaces: $B = \sum_{i=0}^{K-1} R_{\theta_i} v_i \in \mathbb{R}^{22}$, readout $\hat{v}_r = \text{HardSnap}(R_{-\theta_r} B)$.
   - Directly tests the §4 factor-collision vulnerability as $K$ grows ($K = 2 \to 4 \to 8$).

### 1.2 Composable Binary + Unary Operators Over Frozen Step-1 Primitives
All arithmetic executes strictly in the shared 22-dim `ConceptSimplex` wave space using **FROZEN Step-1 `HouseholderTransformTree` weights** (zero weight updates to Step-1 operators!):
- **Binary `ADD(v_a, v_b)`:** Decode snapped index $b^* = \text{arg\,snap}(v_b)$ and apply frozen $T_{\text{add}}(b^*)(v_a)$ → snap!
- **Binary `SUB(v_a, v_b)`:** Apply frozen $T_{\text{add}}((-b^*) \bmod 23)(v_a)$ → snap!
- **Binary `MUL(v_a, v_b)`:** If $b^* = 0$, return $\Phi[0]$; else apply frozen $T_{\text{mul}}(b^*)(v_a)$ → snap!
- **Unary `NEG(v_a)`:** Apply frozen $R_{\text{neg}}(v_a)$ → snap!
*(Every binary hop passes strictly wave-in / wave-out through the frozen Step-1 operators and Juliet's hard-snap ratchet — zero hardcoded arithmetic tables inside the bus or operators!)*

### 1.3 Hidden Wiring Discovery Task (Romeo Proposes, Juliet Certifies by Exact Substitution)
- **Problem Instance:** A hidden 2-node or 3-node computation graph $G$ over $K = 4$ (or $K = 6$) bus slots $(x_0, \dots, x_{K-1}) \in \mathbb{Z}_{23}^K$, e.g.:
  - Depth 2 (2 binary ops, 3 slots): $(x_i \oplus_1 x_j) \oplus_2 x_k$
  - Depth 3 (3 binary ops, 4 slots): $(x_i \oplus_1 x_j) \oplus_2 (x_k \oplus_3 x_l)$ or $((x_i \oplus_1 x_j) \oplus_2 x_k) \oplus_3 x_l$
  where $\oplus_m \in \{\text{ADD}, \text{SUB}, \text{MUL}\}$.
- **What the model sees:** $M_{\text{obs}} = 4$ (train) / $M_{\text{obs}} = 4$ (test) input-output bus trajectories $\{(B^{(m)}, y^{(m)})\}_{m=1}^{M_{\text{obs}}}$ for the unknown graph $G$, PLUS $M_{\text{check}} = 4$ held-out test inputs to evaluate the proposed wiring!
  - Notice how big the wiring space is: for $K = 4$ slots and 3 binary ops, there are $> 10^4$ distinct ordered DAG wirings (and for $K = 6$, $> 10^5$ — far beyond trivial unary lookup!).
- **Romeo (Neural Proposal — Beam of $B = 8$ Candidate Wirings):**
  - Reads the $M_{\text{obs}}$ bus states $B^{(m)}$ via Role-Key queries and emits a ranked beam of $B$ candidate computation graphs $\hat{G}_1, \dots, \hat{G}_B$ (slot pointers + operator choices per node).
- **Juliet (Exact Substitution Certification — `CLAUDE.md §9` Bridge Rule):**
  - Executes each candidate wiring $\hat{G}_b$ on the frozen Step-1 operators **with snap-per-hop at every node** across the $M_{\text{obs}}$ observed bus states.
  - **Hard Proof Check:** Accepts $\hat{G}_b$ **only if** its frozen wave rollout matches **100% ($M_{\text{obs}} / M_{\text{obs}}$) of the observed outputs exactly** (zero soft-score acceptance; if no beam candidate passes exact substitution, Juliet **refuses**!).
  - **Eviction:** Failing candidates are evicted cleanly at the snap/check boundary (Settled Open Question 2).

---

## 2. Splits & Strict OOD Wiring Generalization

- **Training graphs:** 70% of distinct `(op_sequence, slot_topology)` wiring templates (e.g., excluding specific held-out operator combinations AND excluding unseen slot-index permutations!).
- **Strictly Held-Out Evaluation Splits (zero overlap with training graph templates):**
  1. **ID Seen-Template / Unseen-Values:** Seen wiring template on fresh random bus values.
  2. **OOD Unseen Slot Permutation:** Seen operator sequence wired to **held-out slot index assignments** (tests genuine slot-binding equivariance vs. slot memorization!).
  3. **OOD Unseen Operator Composition:** **Held-out operator combinations** never paired during Romeo's training (e.g., `(SUB, MUL, ADD)` held out entirely from training!).
  4. **Bus Crowding Scaling Sweep ($K = 2, 4, 6, 8, 12$ at fixed $D_{\text{bus}} = 128$ and $D_{\text{bus}} = 256$):** Directly compares `DisjointRoleBus` vs. `FlatPhaseBus` under clean ($\sigma=0$) and noisy ($\sigma=0.05$) bus reads.

---

## 3. Experimental Arms (Twinned Across Seeds `2026` & `2027`)

| Arm | Bus | Proposal (Romeo) | Verification (Juliet) | What It Tests |
|---|---|---|---|---|
| **S2-A (`Disjoint + Romeo + Juliet`)** | `DisjointRoleBus` ($D=128$) | Trained Romeo beam ($B=8$) | Frozen Step-1 + Snap + Exact Check | Full V3 Step 2 system |
| **S2-B (`FlatPhase + Romeo + Juliet`)** | `FlatPhaseBus` ($D=22$) | Identical Romeo beam ($B=8$) | Frozen Step-1 + Snap + Exact Check | §4 Factor-collision ablation |
| **S2-C (`Disjoint + Romeo Only`)** | `DisjointRoleBus` ($D=128$) | Identical Romeo top-1 ($B=1$) | **None** (no Juliet check/refusal) | Cutoff test: how much does Juliet's exact check earn? |
| **S2-D (`Random Search + Juliet`)** | `DisjointRoleBus` ($D=128$) | Uniform random beam ($B=8$) | Frozen Step-1 + Snap + Exact Check | Sanity control (June engine lesson: does Romeo beat random/unguided search at the same $B=8$ budget?) |

---

## 4. Pinned Pass Bars & Kill Rules (Final Step Only, Both Seeds)

| Bar | Suite / Metric | **Pass Target (S2-A, BOTH seeds)** |
|---|---|---:|
| **M1: Bus Scaling (`Disjoint` vs `FlatPhase`)** | Exact single-readout accuracy at $K = 4$ and $K = 8$ slots ($D_{\text{bus}} = 256$, $\sigma = 0.05$) | `Disjoint ≥ 99.0%` at $K=4, 8$; beats `FlatPhase` by **`≥ +40.0 pts`** at $K = 8$ |
| **M2: ID Wiring Exactness** | Exact held-out-input match on unseen values for seen templates | **≥ 90.0%** |
| **M3: OOD Slot-Permutation Binding** | Exact match on unseen slot assignments | **≥ 85.0%** |
| **M4: OOD Operator-Composition Binding** | Exact match on held-out operator combinations | **≥ 75.0%** |
| **M5: Juliet Certification Precision (Bridge Rule)** | Precision on **accepted** wirings evaluated on 4 fresh held-out check inputs | **≥ 99.0%** (near-zero false certifications!) |
| **M6: Romeo Beats Unguided Search (`S2-A` vs `S2-D`)** | OOD wiring solve rate at identical beam budget $B = 8$ | **`S2-A` beats `S2-D` by ≥ +50.0 pts** *(proves Romeo genuinely reads structure off the bus!)* |
| **M7: Juliet Cutoff Value (`S2-A` vs `S2-C`)** | Certification precision & solve rate gain over Romeo top-1 without Juliet | **`S2-A` beats `S2-C` on precision by ≥ +5.0 pts AND on solve rate by ≥ +10.0 pts** |

**Kill / Diagnosis Rules (Do Not Bend):**
1. If **S2-A** fails **M1** (`Disjoint` drops below `99%` at $K=8, D_{\text{bus}}=256$) → bus subspace geometry or snap threshold is broken; fix bus before training Romeo.
2. If **S2-A** does NOT beat **S2-D** (`Random Search + Juliet` at $B=8$) by `≥ +50 pts` → Romeo is not reading binding structure off the bus (just guessing); diagnose Romeo's bus-query encoder before adding more beams or couples.
3. If **M5** (Juliet accepted precision) drops below `99.0%` → $M_{\text{obs}} = 4$ check points had accidental collisions over $\mathbb{Z}_{23}$ (theoretical false-positive rate per wrong candidate is $23^{-4} \approx 3.6 \times 10^{-6}$, so `M5 < 99%` would signal a bug in exact check or bus readout!).
4. **Whiteboard Promotion Rule:** Only if **S2-A** hits a clean measured bottleneck (e.g., bus SNR degrades at $K=12, D_{\text{bus}}=128$ → promotes **Active Bus Eviction**, or single-couple Romeo plateaus on Depth-3 OOD wirings → promotes **Multi-Couple / Pilot**) does any parked whiteboard organ enter Step 3!

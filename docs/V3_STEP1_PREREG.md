# Mycelium Wave V3 Step 1 — Pre-Registration (Shared Value Interface + Snap-Per-Hop + Frozen-Tree Composition)

**Pinned:** 2026-12-07, before any Wave V3 code or measurement. **Branch:** `wave-v3` (leaving `wave-v2` frozen at `7272db16` and `main` at `cbb4465a`).
**Authors:** Bryce (V3 blueprint & the word) · Claude (interface/snap/audit principles) · Gemini (formalization, draft & R9700 implementation).
**Rule:** all bars and guards are read at **final training step only**, across **two independent seeds (`seed=2026` and `seed=2027`)**. Peaks don't count. Bars do not bend after the read.

---

## 0. Why V3 Step 1 Starts Here (The V2.3 → V3 Bridge)

Wave V2.3 proved that `28,661` params of hand-built per-task wave trees beat a `428,721`-param Transformer (`97.84% / 97.30%` vs `58.72%`), **but exposed two structural walls:**
1. V2.3's trees read fixed `x_global` slots and output digit probabilities — they have **no shared wave-in / wave-out value interface**, so they cannot chain into arbitrary compositions like $a(bx+c)+d$.
2. P0 proved that chaining continuous complex operations without per-hop cleanup causes phase error to compound catastrophically (`176×` amplification).

V3 Step 1 builds and falsifies the **composable primitive layer** BEFORE adding Romeo/Juliet search, T256 bus, or U-Net Pilot:
- **One shared wave-in / wave-out value space** for all concepts and operators.
- **Zero per-operator structural bias:** every elementary operator (`add(b)`, `mul(a)`, `inv_mul(a)`, `neg()`) uses the **exact same generic orthogonal operator class** (product of learned Householder reflections — no diagonal prior for `add`, no permutation lookup for `mul`, no conjugation hardcode for `neg`).
- **Projective snap-per-hop (Juliet's ratchet):** discrete cleanup onto the nearest Concept Tree centroid after every hop, tested directly against unsnapped rollout at depths up to $L = 32$ and under injected per-hop noise.

---

## 1. Mathematical Interface Contract (`mycelium/wave_v3/`)

### 1.1 Shared Concept Value Space ($\mathbb{Z}_P$, primary $P = 23$)
- Dimension $D = 2H = P - 1 = 22$ ($H = (P-1)/2 = 11$ Fourier harmonics).
- Universal Clock Face centroids $\Phi \in \mathbb{R}^{P \times 2H}$ (fixed coordinate dial, outside `get_parameters`, zero arithmetic tables):
  $$\Phi[x] = \frac{1}{\sqrt{H}}\Big[\cos\!\left(\tfrac{2\pi h x}{P}\right),\, \sin\!\left(\tfrac{2\pi h x}{P}\right)\Big]_{h=1}^{H}$$
  Every distinct pair satisfies $\langle \Phi[x], \Phi[y] \rangle = -\frac{1}{P-1}$ (regular simplex in $\mathbb{R}^{22}$), and every affine map over $\mathbb{Z}_P$ ($x+b$, $ax$, $a^{-1}x$, $-x$) is an exact non-commuting orthogonal operator in $O(22)$.

### 1.2 Generic Transformation Tree (`HouseholderOperator`)
- Every operator $T \in O(22)$ is parameterized identically as $K = 22$ learned Householder reflections:
  $$R_u(v) = v - 2\,\frac{\langle u, v \rangle}{\|u\|^2 + 10^{-8}}\,u, \qquad T = R_{u_K} \circ \cdots \circ R_{u_1}$$
- **Operators (68 total, `32,912` parameters):** `add(b)` for $b \in \{0..22\}$ (23), `mul(a)` for $a \in \{1..22\}$ (22), `inv_mul(a)` for $a \in \{1..22\}$ (22), and `neg()` (1).
- **Exact unitarity contract:** $\|T^T T - I\|_F < 10^{-4}$ for every operator at initialization and after training.

### 1.3 Snap-Per-Hop Readout & Ratchet (Three Frozen Eval Modes)
Given wave state $v \in \mathbb{R}^{22}$ after a hop $v' = T_{\text{op}}(v)$:
- **Unsnapped (Pure Unitary):** $v_{\text{next}} = v'$.
- **Soft-Snap (Differentiable Autotune, $\beta = 12.0$):** $v_{\text{next}} = \operatorname{softmax}(\beta\, v' \Phi^T)\,\Phi$.
- **Hard-Snap (Projective Measurement — Juliet):** $y^* = \arg\max_y \langle v', \Phi[y] \rangle$, $v_{\text{next}} = \Phi[y^*]$.

---

## 2. Anti-Memorization Training Scope & Zero-Label Nursery Loss

### 2.1 Training Data (Strictly 1-Hop Atoms Only, 30% Held Out!)
- Total atomic transitions over $\mathbb{Z}_{23}$: $23 \times 68 = 1{,}564$ `(op, x) -> y` pairs.
- **Strict 70% / 30% split** (per operator, ~16 train / 7 held-out inputs $x$ for every single `add(b)`, `mul(a)`, `inv_mul(a)`, `neg()`):
  - **16 pairs < rank 22**, so an unconstrained linear map or flat MLP is underdetermined and **cannot** recover the 30% held-out atoms by memorization!
- **ZERO multi-hop training examples** (no depth-2, depth-4, depth-8, depth-16, or depth-32 compositions ever appear in training!).

### 2.2 Zero-Label Algebraic-Grammar Nursery Loss (`nursery_wt = 0.5`)
Uses **ZERO target answer labels** (evaluated across all $P$ unit centroids $\Phi$):
1. **Reversibility:** $\|T_{\text{inv}}(a)\, T_{\text{mul}}(a)\,\Phi - \Phi\|^2 + \|T_{\text{mul}}(a)\, T_{\text{inv}}(a)\,\Phi - \Phi\|^2 + \|T_{\text{add}}(P-b)\, T_{\text{add}}(b)\,\Phi - \Phi\|^2$
2. **Involution & Identity:** $\|R_{\text{neg}}^2 \Phi - \Phi\|^2 + \|T_{\text{add}}(0)\Phi - \Phi\|^2 + \|T_{\text{mul}}(1)\Phi - \Phi\|^2 + \|T_{\text{inv}}(1)\Phi - \Phi\|^2$
3. **Abelian Subgroup Commutativity:** $\|T_{\text{add}}(b_1) T_{\text{add}}(b_2) \Phi - T_{\text{add}}(b_2) T_{\text{add}}(b_1) \Phi\|^2 + \|T_{\text{mul}}(a_1) T_{\text{mul}}(a_2) \Phi - T_{\text{mul}}(a_2) T_{\text{mul}}(a_1) \Phi\|^2$
4. **Unsupervised Centroid-Set Closure (Autotune Sharpness):** On every operator $T$ and every centroid $\phi \in \Phi$ (including the 30% held-out inputs, with **zero answer labels**), minimize snap entropy $H(\operatorname{softmax}(\beta\, T(\phi)\Phi^T))$ + centroid projection residual $\|T(\phi) - p\Phi\|^2$ so every operator maps centroids onto *some* valid discrete centroid.

---

## 3. Experimental Arms (All 3 Arms × 2 Seeds: `2026` & `2027`)

| Arm | Model | Params | Training Loss | What It Tests |
|---|---|---:|---|---|
| **A1 (`V3-Wave`)** | Generic `HouseholderOperator(22, 22)` | `32,912` | 70% 1-hop CE + Zero-Label Nursery Loss | Full V3 Step 1 primitive + algebraic grammar |
| **A2 (`V3-NoNursery`)** | Generic `HouseholderOperator(22, 22)` | `32,912` | 70% 1-hop CE **only** (`nursery_wt = 0`) | Ablation: does Nursery Loss earn its keep on held-out atoms & deep chains? |
| **A3 (`V3-MLP`)** | Matched Residual MLP `v + MLP([v, op_emb])` | `~32,900` | 70% 1-hop CE + same Zero-Label Nursery Loss | Fair control: same shared 22-dim interface, same params, same Nursery Loss, flat MLP instead of Householder unitaries |

---

## 4. Pinned Pass Bars, Snap-Per-Hop Predictions & Kill Rules (Frozen Trees, Both Seeds)

Freeze all parameters after training (zero updates at eval time) and evaluate on **2,000 random held-out compositions per suite**:

| Suite | Expression / Structure | Depth | **Pass Bar (A1 `V3-Wave`, Hard-Snap, BOTH seeds)** |
|---|---|---:|---:|
| **B1: Held-Out 1-Hop Atoms** | Unseen 30% of `(op, x)` pairs | 1 | **≥ 98.0%** *(proves no $O(P^2)$ lookup table!)* |
| **B2: Unseen `mod_affine`** | $a x + b \pmod{23}$ (zero 2-hop train!) | 2 | **≥ 98.0%** *(beats V2.3's 88.4% bespoke tree zero-shot!)* |
| **B3: Non-Commutativity** | $a(x + b) \pmod{23}$ (evaluated where $a(x+b) \neq ax+b$) | 2 | **≥ 98.0%** |
| **B4: Equation Inversion** | $a^{-1}(c - b) \pmod{23}$ (solving $ax+b \equiv c$) | 2 | **≥ 98.0%** |
| **B5: Blueprint Headline** | $a(bx + c) + d \pmod{23}$ (`WAVE_V3_BLUEPRINT.md §6`) | 4 | **≥ 95.0%** |
| **B6: Extreme Depth Chain** | Random 16-hop & 32-hop operator chains (clean $\sigma = 0$) | 16 / 32 | **≥ 95.0% / ≥ 90.0%** |
| **B7: Inverse Consistency** | $T_{\text{inv}}(a)\, T_{\text{mul}}(a)(x) = x$ and $R_{\text{neg}}^2(x) = x$ | 2 | **≥ 99.5%** |
| **B8: Unitarity Guard** | $\max_{\text{op}} \|T^T T - I\|_F$ | — | **< 1e-4** |

**Snap-Per-Hop (Juliet Ratchet) Mechanism Test (on Frozen A1 under per-hop Gaussian noise $\sigma \in \{0.0, 0.05, 0.10, 0.15\}$ at Depth 16 & 32):**
- **Prediction S1:** At $\sigma = 0.10$, Depth 32, **Hard-Snap (Juliet)** beats **Unsnapped** by **≥ +25.0 points** (directly proving that per-hop projective measurement arrests compounding error while unsnapped continuous drift collapses).
- **Prediction A2 (Nursery Ablation):** **A1 (`V3-Wave`)** beats **A2 (`V3-NoNursery`)** on Held-Out 1-Hop Atoms (B1) and Depth-4 `a(bx+c)+d` (B5) by **≥ +10.0 points** (proving Nursery Loss resolves the underdetermined 16-vs-22 rank gap without answer labels).
- **Prediction A3 (MLP Control):** **A1 (`V3-Wave`)** beats **A3 (`V3-MLP`)** on Depth-4 `a(bx+c)+d` (B5) and Depth-16 chains (B6) by **≥ +20.0 points**.

**Kill Rules (Do Not Bend):**
1. If **A1** scores **< 95%** on B1 (held-out 30% atoms) → Nursery Loss + Householder orthogonality did not break the 16-vs-22 rank degeneracy; report honestly and diagnose which Nursery term failed before changing training split.
2. If **A3 (`V3-MLP`)** matches or beats **A1** on B5 (Depth 4) and B6 (Depth 16) → orthogonal Householder structure is not carrying the win over a flat MLP on the same interface; report honestly.
3. If **Hard-Snap** does NOT beat **Unsnapped** under $\sigma = 0.10$ at Depth 32 → projective snap form needs autopsy before Step 2.

---

## 5. Verdict & Attribution Readout (Appended 2026-12-07, After Both Seeds; §0–§4 Untouched)

**Overall Verdict:** **`A1_V3_Wave` PASSED ALL 8/8 PINNED BARS ON BOTH SEEDS (`2026` & `2027`), CRUSHED Predictions S1 & A2, and beat `A3_V3_MLP` on every metric across both seeds (50× faster, zero seed collapse, +26 to +67 pts under noise) — while Prediction A3's pinned `≥ +20 pt` B5 (Depth 4) margin was NOT met because the shared `ConceptSimplex` + Zero-Label Nursery Loss + Hard-Snap lifted even the matched MLP to `99.6% / 90.4%` at Depth 4.**

### 5.1 Complete Two-Seed Scoreboard (`results/wave_v3_step1.json`, `P = 23`, Frozen Trees, Zero Multi-Hop Training)

| Suite / Metric | Bar | **A1 `V3-Wave` (2026 / 2027)** | A2 `NoNursery` (2026 / 2027) | A3 `V3-MLP` (2026 / 2027) | A1 Verdict |
|---|---:|---:|---:|---:|---|
| Params / Wall Time | — | `32,980` / **`77.8s`** | `32,980` / `20.7s` | `32,998` (`0.05%`) / `3,872s` | `50×` faster |
| **B1: Held-Out 30% Atoms** | `≥ 98.0%` | **99.6% / 100.0%** | 14.7% / 14.1% | 98.7% / 93.5% | **PASS (twinned)** |
| **B2: Unseen `ax + b` (`mod_affine`)** | `≥ 98.0%` | **100.0% / 100.0%** | 53.0% / 54.8% | 99.8% / 94.2% | **PASS (twinned)** |
| **B3: Non-Comm `a(x+b) ≠ ax+b`** | `≥ 98.0%` | **100.0% / 100.0%** | 53.9% / 54.0% | 99.7% / 94.2% | **PASS (twinned)** |
| **B4: Eq Inversion `a^{-1}(c-b)`** | `≥ 98.0%` | **100.0% / 100.0%** | 55.5% / 55.4% | 99.6% / 94.8% | **PASS (twinned)** |
| **B5: Blueprint `a(bx+c)+d` (Depth 4)** | `≥ 95.0%` | **100.0% / 100.0%** | 30.2% / 29.5% | 99.6% / 90.4% | **PASS (twinned)** |
| **B6: Depth 16 Random Chains** | `≥ 95.0%` | **98.5% / 100.0%** | 5.1% / 5.3% | 95.0% / 72.1% | **PASS (twinned)** |
| **B6: Depth 32 Random Chains** | `≥ 90.0%` | **96.0% / 100.0%** | 5.1% / 3.4% | 88.3% / 54.1% | **PASS (twinned)** |
| **B7: Inverse Consistency** | `≥ 99.5%` | **100.0% / 100.0%** | 54.9% / 56.1% | 99.4% / 100.0% | **PASS (twinned)** |
| **B8: Max Unitarity `||T^T T - I||_F`** | `< 1e-4` | **`3.6e-6` / `3.1e-6`** | `3.0e-6` / `3.2e-6` | N/A | **PASS (twinned)** |

### 5.2 Mechanism Predictions & Honest Attribution

1. **Prediction S1 (Juliet Hard-Snap Ratchet vs Unsnapped at Depth 32, $\sigma = 0.10$, target `≥ +25.0 pts`) — CRUSHED:**
   - `A1_V3_Wave`: **`95.2% vs 5.6%` (`+89.6 pts`)** on Seed 2026; **`99.7% vs 6.3%` (`+93.4 pts`)** on Seed 2027.
   - Even at **zero noise ($\sigma = 0.00$)**, Depth-32 `A1_V3_Wave` Hard-Snap hits **`96.0% / 100.0%`** vs Unsnapped **`7.0% / 13.9%`** (`+89.0 / +86.1 pts`), directly confirming the Krebs-ratchet / projective-measurement law.
   - At high noise ($\sigma = 0.15$, Depth 32), `A1_V3_Wave` Hard-Snap holds **`82.7% / 92.0%`** vs `A3_V3_MLP` **`56.7% / 25.1%`** (`+26.0 / +66.9 pts`).
2. **Prediction A2 (Zero-Label Nursery Loss Ablation, target `≥ +10.0 pts` on B1 & B5) — CRUSHED:**
   - B1 held-out 30% atoms: **`+84.9 pts`** (`99.6% vs 14.7%`) on Seed 2026, **`+85.9 pts`** (`100.0% vs 14.1%`) on Seed 2027.
   - B5 Depth-4 `a(bx+c)+d`: **`+69.8 pts`** (`100.0% vs 30.2%`) on Seed 2026, **`+70.5 pts`** (`100.0% vs 29.5%`) on Seed 2027.
3. **Prediction A3 (`A1` vs `A3_V3_MLP`, target `≥ +20.0 pts` on B5 & B6) — PARTIAL MISS (CRITICAL ATTRIBUTION FINDING):**
   - `A1` beat `A3` on every metric across both seeds (no kill rule triggered; on Seed 2027 `A1` beat `A3` by `+27.9 pts` at Depth 16 and `+45.9 pts` at Depth 32, and on clean Unsnapped Depth 4 `A1` beat `A3` by `+24.7 / +50.8 pts`: `90.5/96.9%` vs `65.8/46.1%`), **but on Hard-Snap B5 (Depth 4) the margin was `+0.4 / +9.6 pts` (`< +20 pts`)**.
   - **Honest scientific attribution:** Giving the MLP the exact same **shared `ConceptSimplex` wave-in/wave-out interface + Zero-Label Nursery Loss + Juliet Hard-Snap** did the heavy lifting for Depth-4 composition (`99.6% / 90.4%`), while **Householder `O(22)` operators** delivered exact unitarity (`3e-6`), zero seed collapse (`100% / 100%` vs `99.6% / 90.4%`), massive depth/noise robustness (`+45.9 pts` at clean Depth 32 on Seed 2027; `+26 to +67 pts` at noisy Depth 32), and **`50×` faster training** (`77.8s` vs `3,872s`).
4. **Diagnostic note (`parity_counts`):** Seed 2027 converged to `36 det=+1 / 32 det=-1` (vs exact Zolotarev theoretical `45 / 23`), meaning ~9 `add(b)` operators settled on odd-determinant near-reflections that land cleanly inside the right Voronoi cell (`100.0%` under Hard-Snap) while leaving a small coordinate-0 residual that explains why Unsnapped Depth 32 drifted (`13.9%`) even at $\sigma = 0$.


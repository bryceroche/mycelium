# Mycelium Wave V3 — Architecture Blueprint & Engineering Spec

> **North Star:** *"Memorize the vocabulary. Learn the algebra. Compute the sentence."*
>
> Aggressively memorize $O(N + M)$ hierarchical atoms across two trees; never memorize an $O(N \times M)$ SQL cross-join lookup table. Pure differentiable wave-physics solver end-to-end, natively aligned with post-GPU silicon photonics.

---

## 0. Immediate Queue: Closing the Wave V2.3 Ledger

Before writing V3 code, close the scientific ledger on **Wave V2.3** (`a3c048bc`, Run 16A = **95.45% ID**, **5/5 Section 4 bars**, **4/4 regression guards**):

1. **Seed Verification & Doc Cleanup:** Inspect `results/wave_day1_falsification_run16a.json` to confirm whether Run 16A ran on `--seed 2026` or `--seed 42`, and fix minor doc typos in `docs/WAVE_V2_3_ONBOARDING.md`.
2. **Run `16T` (Seed Twin):** Identical data split and batch order, fresh `--init-seed` (varying model initialization + dropout stream only) to verify reproducibility of the $0.45$-point margin above the $95.0\%$ bar.
3. **Fresh ~429k Matched Baseline:** Train a parameter-matched Transformer (`d=88, ff=248`, $0.13\%$ param diff) once `16T` clears.
4. **Run 17 Logit-Margin Autopsy & Fix:**
   - Measure raw Wave-core logit margin vs. each tree's bounded log-prob margin (by task, digit, and sign) on 16A's checkpoint to explain why `mod_add` ($g_{\text{wave}} = 0.128$) held $99.9\%$ while `linear_eq` ($g_{\text{wave}} = 0.079$) dropped from $100.0\%$ un-gated to $92.7\%$ routed.
   - If scale mismatch is confirmed, switch `mycelium/wave/solver.py` from raw logit mixing ($\sum_k g_k \ell_k$) to probability-space mixing ($\log \sum_k g_k p_k$), with **$\text{ECE} < 0.05$ registered as an explicit guard**.

---

## 1. Transformer $\to$ Mycelium Wave V3 Replacement Map

Wave V3 replaces every standard Transformer primitive with a reversible, wave-native counterpart:

| Standard Transformer | Mycelium Wave V3 | Core Mechanism & Advantage |
| :--- | :--- | :--- |
| **Dot-Product Attention** | **Phase Binding & Conjugate Unbinding** | Reversible interference with orthogonal keys; eliminates $O(N \times M)$ SQL cross-joins. |
| **MLP Layers** | **Two Hierarchical Trees** (Concept + Transform) | Memorize $O(N)$ nouns and $O(M)$ operators; compose complex expressions dynamically. |
| **Residual Stream** | **T256 Bus + Notebook** | Multiplexed wave lanes ("tightly packed luggage") with active logging and surgical unwinding. |
| **RoPE** | **Dual Clockwork + Universal Clock Anchor** | Prime-geared bus timestamps (carry-free) + shared Log-10 tree altitude clock. |
| **Multi-Head Attention** | **4 Romeo & Juliet Couples + Rainbow Prism** | 4 frequency-partitioned couples communicating via phase-keyed bus packets. |
| **Dense Weight Matrices** | **Reflections & Unitary Permutations** | Exact norm-preserving ops ($R^2 = I$, $R_\beta R_\alpha = \text{rotation}$, Cayley unitarity). |
| **Global Answer Loss** | **Algebraic-Grammar Nursery Loss** | Supervises operator laws ($T^{-1}T=I$, $R^2=I$, associativity) before router competition. |
| **Continuous Drift** | **Autotune (Centroid Snap)** | Soft-to-sharp cleanup snapping drifting waves onto nearest Concept/Transform tree nodes. |

---

## 2. Mathematical & Structural Pillars

### 2.1 Order Matters (Non-Commutativity & Unified Affine Group)
Scalar complex multiplication is commutative ($z_1 z_2 = z_2 z_1$), which erases operator order—fatal for algebra where $a(x + b) \neq ax + b$.

* **Reflections Generate Ordered Rotations:** Two individually reversible reflections compose into a rotation:
  $$R_\beta R_\alpha(z) = e^{2i(\beta - \alpha)} z, \qquad R_\alpha R_\beta = (R_\beta R_\alpha)^{-1}$$
  Learning mirrors in the Transformation Tree generates ordered rotations through composition.
* **Unifying `InverseLinearTree` and `PrimeClockTree`:** Both $ax + b = c$ and $y = ax + b \pmod P$ belong to the same **affine group**:
  $$T_{a,b}(x) = ax + b, \qquad T_{a,b} \circ T_{c,d} = T_{ac, \, ad+b}, \qquad T_{a,b}^{-1} = T_{a^{-1}, \, -a^{-1}b}$$
  While 2D phase rotations preserve distance and cannot express arbitrary scaling, **modular scaling by a nonzero element is a permutation over $\mathbb{Z}_P$**, which lifts to a **non-commuting unitary operator** in higher dimensions. This provides a unified, reversible primitive to collapse V2.3's task-specific trees into two general trees.
* **Exact Unitarity & Complex Muon:** Parameterize unitary Transformation operators via the **Cayley transform**:
  $$U = (I - A)(I + A)^{-1} \quad (\text{for skew-Hermitian } A)$$
  and use the conjugate transpose $XX^H$ (not $XX^T$) in Complex Muon Newton-Schulz orthogonalization.

### 2.2 Rainbow Spectral Decomposition (Entry Prism) & U-Net Funnel
* **Rainbow Prism (Entry Bookend):** Splits raw input into 4 distinct spectral bands using **learned spectral projections** (not a raw 1D position-axis FFT, and with explicit learned Concept/Transform separation rather than an overloaded Hilbert split).
* **U-Net Waist ($512 \to 64$ dim) + Skip Connections:**
  * **Encoder ($512 \to 64$):** Acts as a low-pass filter on the Log-10 hierarchy. High-frequency leaf details (digits, signs, constants) are stripped out, leaving only the slow, root-level **silhouette** in the 64-dim Pilot waist—making $O(N \times M)$ memorization physically impossible.
  * **Skip Connections:** Carry exact high-frequency leaf packets (digits, constants, Prime Timestamps) untouched around the bottleneck.
  * **Decoder ($64 \to 512$):** Binds the Pilot's top-down abstract strategy with concrete leaves from the skips, writes the result to the T256 bus, and passes it through **Autotune**.

### 2.3 Dual Clockwork & Hierarchical Trees
Every state has two independent coordinates—**when** it happened, and **how zoomed-in** it is:

1. **Prime-Geared Clock (T256 Bus Timestamp — *When*):**
   - Uncoupled coprime gears (e.g., $3, 5, 7, 11, 13$) with **zero carries**.
   - Non-repeating horizon of $3 \times 5 \times 7 \times 11 \times 13 = 15{,}015$ beats.
   - Smooth, reversible phase rotation for stamping bus packets and executing surgical unwinding.
2. **Shared Log-Base-10 Clock + Learned Offset (Tree Altitude — *How Deep*):**
   - One shared Log-10 clock drives both the **Concept Tree** and **Transformation Tree** in lockstep from abstract roots (slow gears, Breath 1) down to concrete leaves (fast gears, Breath 6).
   - A small **learned relative offset** between the two trees allows high-level Transformations (e.g., *"invert affine map"*) to act directly on leaf-level Concepts without losing coarse-to-fine sync.
3. **Universal Clock Face Anchor:**
   - Fixed Fourier reference dial ($e^{i 2\pi h r / P}$) breaks rotational symmetry saddles without hardcoding arithmetic tables.

| Tree Altitude | Log-10 Gear Speed | Concept Tree ("Nouns") | Transformation Tree ("Verbs") |
| :--- | :--- | :--- | :--- |
| **Roots (Top)** | Slowest gears | *Invertible equation, modular ring, conserved quantity* | *Isolate unknown, invert group action, decompose* |
| **Branches (Mid)** | Medium gears | *Linear term ($ax+b$), 3-digit integer, prime modulus* | *Affine map, carry propagation, reflection* |
| **Leaves (Bottom)** | Fastest gears | *Digit `7`, variable `x`, sign `-`, modulus `17`* | *Add `3`, flip sign, carry `1`* |

---

## 3. T256 Bus Packet Protocol (Keys, Message Passing & Autotune)

Every organ (Two Trees, 4 Couples, Notebook, 64-dim Pilot) communicates via one universal CDMA-style packet format, with a **confidence scalar decoupled from AGC** so gain control never squashes $|z|$:

$$\text{Packet} = \underbrace{\text{Key}_{\text{role}} \odot \text{Clock}_{\text{prime}}(t)}_{\text{Address + Timestamp}} \;\odot\; \underbrace{\text{Band}_{\text{log10}}}_{\text{Tree Altitude}} \;\odot\; \underbrace{(\text{Concept} \odot \text{Transform})}_{\text{Payload}}$$

### The 4-Step Hop Protocol
1. **Stamp & Broadcast (Write):** Bind payload with a Role Key, Prime Timestamp, and Log-10 band; superimpose onto the T256 bus.
2. **Tune & Unbind (Read):** Receiver multiplies the bus by $\overline{\text{Key}}$ (constructive interference recovers the target packet; non-matching packets remain low-level background static).
3. **Autotune (De-Noise Repeater):** Immediately snap the unbound wave onto the nearest centroid on the Concept Tree or Transformation Tree (coarse-to-fine, soft early $\to$ sharp late) to wipe bus cross-talk back to zero before the next beat.
4. **Surgical Cancel (Unwind):** On contradiction, broadcast the exact negative phase at a specific Prime Timestamp to cancel *only* that bad branch from the Notebook while leaving all other established facts intact.

---

## 4. Mycelium Multi-Headed Attention & 6-Breath Dynamics

### 4.1 Four Romeo & Juliet Couples (Spectral Partitioning)
* **Distinct Weights per Couple:** All 4 couples have their own distinct weights (preventing symmetry collapse), reused across all 6 breaths (*couples specialize; breaths do not*).
* **Rainbow Spectral Partitioning:** The Entry Prism partitions the 512-dim state into 4 spectral bands, with each Romeo & Juliet couple owning one band (spanning macro structure down to leaf-level carries).
* **Two-Stroke 4-Beat Pulse:** Within each 4-beat breath (mapping to the 4 derivatives of the sine wave), **Romeo** (2 beats) explores and proposes candidate bindings across the Two Trees, and **Juliet** (2 beats) locks down via annealed Belief Propagation and Autotune.
* **Cross-Couple Message Passing:** Replaces the Transformer's dense $W_O$ mixer. Couples communicate across bands via explicit Role Keys on the T256 bus (top-down strategy packets from slow bands $\to$ fast bands; bottom-up contradiction alerts from fast bands $\to$ slow bands + Pilot), with Autotune cleaning up cross-talk at every receiving doorway.

### 4.2 6-Breath Hexagonal Geometry & Tier 7 Anchor
* **6 Breaths $\times$ 60°:** Six 60° phase rotations complete a 360° hexagonal crystal symmetry, preventing the state from collapsing onto a single axis ("no barn-dooring").
* **Tier 7 Anchor ("Shoulders to the Fall Line"):** While the 6 breaths carve 60° turns underneath, Tier 7 remains squared straight down the fall line as the unmoving reference spine (universal clock face + Pilot invariant objective).

### 4.3 The 64-Dim Pilot: Central Banker + Course Forerunner
* **4× Lookahead:** Runs 4 mini-beats ahead in the 64-dim waist to preview the next breath's interference before committing the 512-dim main engine.
* **Central Banker Knobs:** Dynamically regulates:
  * **White-Noise Temperature:** High in Breaths 1–2 (breaks symmetry saddles, enables stochastic resonance to lift weak signals over detection thresholds), annealed to zero by Breath 6.
  * **Kuramoto Coupling:** Loose early for exploration; tight late for phase-locking.
  * **Spatial Frequency & Damping:** Keeps the main engine smoothly thrumming (with backward-gradient guards on dissipative damping $e^{-D\Delta t}$).
* **Course Forerunner (Ski Turning Radius & Clip-In Bindings):** Couple weights never change across breaths. Instead, the Pilot clips the 4 couples into different turning radii matching the current Log-10 terrain:
  * **Breaths 1–2 (Roots):** *Downhill skis* (wide, global arcs).
  * **Breaths 3–4 (Branches):** *Giant Slalom skis* (mid-tree structural turns).
  * **Breaths 5–6 (Leaves):** *Slalom skis* (tight, rapid leaf pivots and carries).

---

## 5. Algebraic-Grammar Nursery Loss

Upgrade V2.3's answer-level `--tree-aux-wt` into an **Algebraic-Grammar Nursery Loss** that directly supervises the laws of motion inside the Transformation Tree:

| Auxiliary Loss | Algebraic Property Enforced |
| :--- | :--- |
| $T^{-1} T(x) = x$ | **Reversibility / Inverse Consistency** |
| $R(R(x)) = x$ | **Involution (Reflection)** |
| $I(x) = x$ | **Identity** |
| $(T_1 \circ T_2) \circ T_3 = T_1 \circ (T_2 \circ T_3)$ | **Associativity** |
| $T_{1, b_1} \circ T_{1, b_2} = T_{1, b_1 + b_2}$ | **Translation Composition** |
| $T_{a_1, 0} \circ T_{a_2, 0} = T_{a_1 a_2, 0}$ | **Scaling Composition** |

---

## 6. V3 Day-1 Falsification Experiment: Frozen-Tree Composition Test

Before building the full T256 bus, U-Net waist, or photonic mapping, isolate the shared **Concept Tree** and **Transformation Tree** and run a strict compositional generalization test:

* **Training (Atoms + Grammar Only):** Train strictly on elementary operators ($x + b$, $ax$, $-x$, $a^{-1}x$) plus the Algebraic-Grammar Nursery Loss.
* **Freeze Both Trees Completely:** Zero task-specific branches; no weight updates to either tree at test time.
* **Held-Out Evaluation (Unseen Compositions & Depths):**
  * $ax + b$
  * $a^{-1}(c - b)$
  * $a(bx + c) + d$
  * $ax + b \pmod P$
* **Pass Criteria:** Frozen trees solve unseen operator combinations and operand pairs, generalize to greater composition depths, and maintain measurable inverse consistency.

---

## 7. Physical Intuition $\to$ Engineering Mechanism Glossary

* **Crystal Lattice:** Repeating $O(N+M)$ unit cell braced on orthogonal axes; local defects anneal out without melting the whole structure.
* **Wind-Patterned Sand:** Resonant frequency generates infinite OOD ripples instead of memorizing grain-by-grain GPS coordinates.
* **Panama Hats & Context:** Bind Concept ("person") $\times$ Transform ("hat") dynamically—never store a joint lookup table.
* **No Barn-Dooring:** Orthogonal holds (Concept, Transform, Clock Anchor, Tier 7) prevent phase collapse onto a single hinge.
* **Time Zone Line:** Smooth, differentiable phase flow inside a zone; sharp discrete snap at carry/wrap boundaries.
* **Serrated Scissors:** Anchored clock wells and Autotune centroids grip slippery continuous phase so surgical cuts don't slide.
* **Karaoke Mode:** Sliding active-focus window highlighting the current bound clause while keeping background context live.
* **Best Line Driving:** Minimum-curvature trajectory through phase space steered by the Forerunner Pilot.
* **Tightly Packed Luggage:** High-density, zero-waste orthogonal phase packing on the T256 bus.

---

## 8. Scientific Guardrails & Open Hypotheses

Treat the following as testable hypotheses—not axioms—throughout V3 implementation:

1. **Audit against hidden $O(N \times M)$ tables:** Verify that bilinear binding layers cannot silently memorize cross-joins in their weights.
2. **Interference $\neq$ automatic logic:** Empirically test whether destructive interference suppresses logical contradictions.
3. **Waist separation must be earned:** Confirm that the Rainbow Prism / Log-10 routing actually keeps surface digits on the skips and abstract structure in the 64-dim waist.
4. **Backward gradient health through damping:** Guard dissipative $e^{-D\Delta t}$ terms across 24 beats so early breaths maintain healthy gradients ($\|g_{b0}\|/\|g_{b5}\| \ge 0.01$).
5. **Pre-registration discipline:** Pin predictions, pass bars, and kill criteria before every GPU run; report final-step metrics only (no cherry-picked peaks); verify narrow margins with twin seeds.
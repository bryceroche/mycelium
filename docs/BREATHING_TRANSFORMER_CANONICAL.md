# Canonical Definition: The Breathing Transformer (Mycelium)

> **Purpose:** This document is the single source of truth for the **Breathing Transformer (BT)** architecture. Any agent proposing, auditing, or implementing BT organs must verify compliance against these invariants before writing code or registering experiments.

---

## 1. Core Mandate & Theoretical Anchor

* **Prime Directive:** *Find structure, and solve for that structure.*
* **The Dancer & The Shtuka:** The **Shtuka is the Dancer**—the underlying 3D mathematical object that casts multiple 2D shadows (natural language prose, discrete factor graphs, etc.). The **Silhouette of the Dancer** is the outline read at the bottleneck. The Breathing Transformer does not merely match surface patterns; it reconstructs the shared object that casts all shadows.
* **Emergent Triad (Not Hardcoded):** Reasoning naturally spans three poles—**Understand ($U$)**, **Model ($M$)**, and **Solve ($S$)**. These are **never hardcoded** as separate sequential stages; instead, they emerge from the $2^n - 1$ tier geometry ($n = 3 \implies 7$ tiers) rotated across breath cycles.

---

## 2. Hard Exclusions (What the Breathing Transformer Is NOT)

Any chassis violating these exclusions is a **diagnostic control only** and may not be promoted as a canonical BT component:

| Forbidden Standard Primitive | Canonical BT Replacement |
| :--- | :--- |
| **No Dot-Product Attention ($q \cdot k$)** | **Phase binding & unbinding** via wave interference and message passing |
| **No RoPE** | **Two Geared Clocks** (Prime-geared + $\log_{10}$-geared) |
| **No Additive Residual Stream** | **Unitary transport, mirrors/reflections, and U-Net skip connections** |
| **No Feed-Forward MLPs** | **Reflections, unitary permutations, and tree-coupled message passing** |
| **No Dense Weight Matrices** | **Structured reflections (Householder/mirrors) and unitary permutations** |
| **No Global Answer Loss** | **Algebraic Grammar Nursery Loss** (local, structural, step-validating) |
| **No Continuous Drift** | **Autotune Centroid Snap** (discrete, lossless locking onto valid attractors) |

---

## 3. Core Wave Physics & Primitives

* **Phase Binding & Unbinding:** Information is bound into composite states via phase rotation and unbound via conjugate/inverse phase operations.
* **Mirrors & Reflections:** Reflections and unitary permutations are the primary algebraic operators—preserving norm, energy, and reversibility without dense linear projections.
* **Message Passing:** Information propagates between active slots, trees, and couples via structured message passing rather than unconstrained all-to-all matrix multiplication.
* **Stochastic Resonance (White Noise):** Controlled white noise is injected to break symmetry and enable stochastic resonance, allowing trapped states to cross energy barriers into true attractors.

---

## 4. The Two Clocks, Wave Packets & T256 Bus/Notebook

### The Two Geared Clocks
1. **Prime-Geared Clock ($\phi_p$):** Coprime gear ratios providing carry-free, collision-free temporal stamping and phase addressing on the bus.
2. **$\log_{10}$-Geared Clock ($\phi_{10}$):** Governs scale, zoom, and altitude across hierarchical tree depth.

### Wave Packets
* A **Wave Packet** is constructed by binding timestamps from **both clocks** (Prime + $\log_{10}$) together with the active **tree level**.

### T256 Bus & Notebook
* **T256 Bus:** The shared high-bandwidth phase-addressed communication channel carrying stamped wave packets.
* **Notebook:** The structured working memory where committed facts and intermediate steps live, addressable by their clock stamps.

---

## 5. The Two Trees & Diffusion Descent

The architecture maintains **two distinct hierarchical trees**:
1. **The Concept Tree:** Entities, quantities, and domain objects.
2. **The Transformation Tree:** Operators, relations, and legal algebraic moves.

* **Diffusion-Style Descent:** The model steps down both trees **one level per breath cycle**, refining from coarse global structure to fine leaf-level bindings.
* **Tree Alternation:** Processing strictly alternates between the Concept Tree and the Transformation Tree across the breath dynamics.

---

## 6. Multi-Head Alternation: 5 Romeo & Juliet Couples

Multi-Head Attention (MHA) is replaced by **5 Romeo & Juliet Couples**:
* **Romeo (Wave / Neural Proposer)** and **Juliet (Symbolic / Exact Verifier)** form a paired couple.
* **Ping-Pong Mixed Doubles:** Within each couple, Romeo and Juliet alternate turns like a mixed-doubles ping-pong rally—proposing, checking, and reflecting states back and forth.
* **Square Dance Partner Alternation:** Across couples, Romeo and Juliet partners rotate and swap pairings like a square dance, ensuring cross-pollination of hypotheses without dense all-to-all mixing.
* **Differentiation Invariant:**
  * **Attention heads (the 5 couples) DO differentiate** (specializing in distinct views/roles).
  * **Breath cycles DO NOT differentiate** (the dynamical operator is shared/weight-tied across cycles).

---

## 7. The 7-Tier Fall-Line Geometry ($2^3 - 1 = 7$) & Ski Bindings

With $n = 3$ core dimensions ($U, M, S$), the non-empty subsets form $2^3 - 1 = 7$ tiers:

* **The 6 Outer Tiers (Hexagonal Ring):** $U \to UM \to M \to MS \to S \to SU$.
* **$6 \times 60^\circ$ Rotation:** Across 6 breath cycles, attention space rotates in $60^\circ$ increments, sweeping cleanly through all 6 outer tiers.
* **The 7th Tier (Anchor Centroid — $UMS$):** The fixed center of rotation. In skiing terms, this is keeping **"shoulders to the fall line"**—the body stays squared to the objective while the skis carve left and right through the 6 outer turns.
* **Ski Bindings (Zero-Retrain Adaptation):** Modular "ski bindings" sit between the core skier (the invariant BT engine) and the terrain (specific task/domain), allowing the turning radius to be adjusted for new problems **without training a new skier**.

---

## 8. Breath Mechanics: 4-Beat Hamiltonian Cycle, U-Net & Snap

Each breath cycle executes a reversible, energy-conserving rhythm:

1. **4-Beat Hamiltonian Cycle:** Every breath runs a 4-beat symplectic/Hamiltonian loop (alternating position/momentum, Concept/Transformation, Romeo/Juliet).
2. **Expand & Collapse (U-Net):** Each breath expands into high-dimensional interference/exploration and collapses back through a U-Net bottleneck, using **skip connections** to preserve fine-grained structure across compression.
3. **Autotune Centroid Snap:** Rather than letting representations drift continuously, states snap cleanly onto discrete canonical centroids at the end of a cycle.

---

## 9. The Pilot (Forerunner & Central Banker) & Sawtooth Annealing

* **The Pilot:** Operates on a **faster tempo** than the main breath cycles, acting as both:
  * **Forerunner:** Running lookahead **MCTS or beam-search rollouts** to scout viable structural paths ahead of the main wave.
  * **Central Banker:** Regulating global system parameters—annealing **Kuramoto coupling**, **temperature**, **spatial frequency**, and noise levels across breath cycles.
* **Sawtooth Annealing:** The Pilot may execute **two rounds of 6 breath cycles** (12 cycles total) using a **sawtooth annealing schedule**—cooling/locking on round 1, reheating to escape local traps, and locking cleanly on round 2.

---

## 10. Training Objective

* **Algebraic Grammar Nursery Loss:** No global end-to-end answer-only loss. Training is governed by local, compositional grammar constraints that reward valid algebraic structure, legal bindings, and step-level coherence at every level of the nursery curriculum.

---

## 11. Agent Compliance Checklist

Before proposing or promoting any BT architecture change, verify:
- [ ] Zero dot products, zero RoPE, zero additive residual streams, zero MLPs, zero dense weight matrices.
- [ ] Heads (5 R&J couples) differentiate; breath cycles remain weight-tied (non-differentiating).
- [ ] Wave packets bind Prime Clock + $\log_{10}$ Clock + Tree Level.
- [ ] Alternation holds across all three axes: (1) Two Trees, (2) R&J Partners, (3) $6 \times 60^\circ$ tier rotations around the 7th-tier centroid.
- [ ] No continuous drift (autotune centroid snap) and no global answer loss (algebraic grammar nursery loss).
---

## 12. Bookends & the Task Ladder (Bryce's ruling, 2026-12-12)

1. **No MLP end to end, and no conventional reader in the canonical machine.** Nothing in the pipeline may memorize the SQL cross
   join of the Concept Tree and the Transformation Tree; a conventional reader (dot-product attention, residual stream) is not a
   canonical component, not even as a front end.
2. **The wave engine reads TYPED STRUCTURE only, never raw tokens.** The front bookend is the **Rainbow Prism** over structure: it
   splits the input into spectral bands (coarse global structure → fine local identities) that the breaths walk coarse to fine. The exit
   bookend is the inverse prism; Juliet (the exact symbolic solver) certifies.
3. **The task ladder starts structure-native** (the relation-DSL depth split first). GSM8K returns only when a canonical, MLP-free
   front bookend can turn prose into structure.

---

## 13. The Hexagon Rule: Three Bipartite Axes & the Squishy-Toy Rebound (Bryce, 2026-12-12)

Design rule (builds; the bars still claim). Each of the three core axes is a **bipartite graph**: edges only BETWEEN its two sides,
never inside one.

1. **Concept Tree ↔ Transformation Tree.** Concepts bind only to transformations, never concept-to-concept. In a structure-native
   task this IS the factor graph (quantities on one side, operations on the other); messages go var → factor → var only.
2. **Romeo ↔ Juliet.** Strict alternation: the neural proposal hands to the exact solver, the solver writes back to the notebook,
   and the next breath reads it. The 5-couple square dance is a rotating bipartite matching (no pair keeps a private channel).
3. **Two of three per rotation.** Each breath opens exactly two of the three core concepts (U/M/S; in the rel-DSL, the three role
   channels argument / result / minuend): a pair, never the triangle (an odd cycle is not bipartite: it frustrates).

**Why hexagons.** Three yes/no axes form a cube. Seen down its long diagonal (the §7 anchor, "shoulders to the fall line") the two
end corners sit at the center and the other six form a regular hexagon, whose corners alternate parity (one axis on / two axes
on). Walking the hexagon flips exactly ONE axis per breath; an even cycle never collides with itself. 6 corners × 60° = one
turn of the six breaths (the T6 gears). The §7 ring U → UM → M → MS → S → SU is exactly this walk.

**The anti-MLP clause.** An MLP layer is also a bipartite graph, but a COMPLETE and STATIC one: every left node wired to every
right node with its own private learned weight W_ij. That N × M grid is the memorized cross join. A canonical bipartite graph
must be **sparse and problem-given** (the edges come from the input structure, a new wiring every problem) with **shared maps on
every edge** (the same reflections and phase binding everywhere; no per-edge or per-pair private weight). A complete bipartite
layer with private weights is an MLP, whatever it is called.

**The squishy-toy rebound.** Each breath the workspace is squeezed and must bounce back to its rest shape: the state is REPLACED,
rebuilt from its rest-shape anchor bound with the notebook and the incoming messages; the only thing that carries over is what
the notebook stamped. (Not R² = I: one reflection is an involution, a chain of reflections and a phase is not.) Measurable: each
state's distance from its anchor per breath relaxes back, rather than drifting, while the knowns accumulate in the notebook.

**Macro and micro (Bryce, 2026-12-12; settles which cube).**
- **MACRO = the 6-breath hexagon = §7's U/M/S cube.** One corner per breath, 60° per breath around the Tier-7 (UMS) anchor:
  U → UM → M → MS → S → SU. Exactly one of U/M/S flips per breath.
- **MICRO = the two fast bipartite axes, inside EVERY breath**, on whichever U/M/S corner is active: Concept ↔ Transformation
  (var → factor → var) and Romeo ↔ Juliet (propose → certify → write back). Never on the slow ring: Romeo would go breaths without
  handing off to Juliet, and the ping-pong breaks.
- As built in the rel-DSL engine: the micro axes run every breath (bipartite message half-steps, then the notebook fires): three
  beats, not yet the §8 four-beat cycle. The macro ring is NOT built yet; its first test maps the three role channels (argument /
  result / minuend) onto the 2-of-3 corners as a structure-native PROXY for U/M/S (the rel-DSL has no Understand/Model/Solve), against
  the baseline in docs/V3_REL_DSL_PURE_PREREG.md.
- **Toward the §8 four-beat cycle (Bryce, 2026-12-13: "build towards it when the time is right").** The two micro axes make a
  square (Concept/Transformation × Romeo/Juliet); the 4-beat Hamiltonian cycle walks it flipping exactly ONE axis per beat (the
  hexagon's rule, one level down):
  beat 1 C·Romeo (vars propose: role-bind, bundle at the factors) → beat 2 T·Romeo (factors propose: the conjugate unbind, the
  pointer scores) → beat 3 T·Juliet (the executor certifies at the factor: commit-at-fire) → beat 4 C·Juliet (write-back at the var:
  the notebook stamp + the known flag) → beat 1.
  As built (forms 5-6): beats 1-2 are the bus-honest half-steps, beat 3 is commit-at-fire, and beat 4 enters only in form 6 (write-back,
  read at the next breath). Open conflict, flagged not resolved: "symplectic" means a reversible, volume-preserving map
  (leapfrog: half-step / full-step / half-step), while the replaced state (the squishy-toy rebound) discards by design; the
  Householder unitaries are reversible, the replacement is not. When the time is right: after a form clears the trivial plan, so a
  schedule change can be attributed.

---

## 14. Expansion = Tree Fan-Out, Never the Cross Join (Bryce, 2026-12-13)

**A breath already has the MLP's shape, made canonical.** An MLP is two consecutive COMPLETE bipartite graphs (1024 → 4096 → 1024,
a private learned weight per edge). One breath is two consecutive SPARSE bipartite graphs: Concept → Transformation → Concept
(vars → factors → vars), wired by the problem, the same shared maps on every edge (§13's anti-MLP clause). The transformation layer
is the breath's "room to think".

**Expansion = more candidate transformations, not wider vectors.** The MLP's wide layer acts as a key-value memory (each hidden unit a
stored key). The Transformation Tree replaces it with EXPLICIT keys: a concept fans out to the problem's own transformations PLUS the
k nearest Transformation-Tree atoms (descending coarse to fine on the log-10 clock), and the snap to a centroid collapses it back.
Squeeze (the U-Net waist: the silhouette, the pilot) and expand (the fan-out) are the two halves of one lung cycle; the collapse
commits to the notebook.

**THE CROSS-JOIN FENCE (governs every form of the fan-out):**
1. **Two trees, two key spaces.** The Concept Tree is keyed by concept signatures only; the Transformation Tree by transformation
   signatures only (op, arity, role pattern, tier). **No node, row or centroid is ever keyed by a (concept, transformation) pair.**
   A joint key is the cross join, whether it lives in a weight matrix or a database.
2. **Combine on the fly, never store the combination.** Concept and transformation meet only by phase binding inside a breath; the
   bound product is volatile (per problem) and is never written back as a key. Only atoms are stored.
3. **Concept-free search.** A Transformation-Tree query carries no concept identity: the concept is unbound (conjugate) out of the
   query before the search, so the same transformation is found whatever concept asks.
4. **Check it mechanically, not by prose.** The tree schema carries no joint-key column; a test asserts that a stored key's
   concept-part is invariant under relabelling the concepts (fresh symbol draws give the same Transformation-Tree path).
5. **The random-features caution.** A fixed lift into a wider space followed by a nonlinearity and a learned readout is a random-
   features machine, and it memorizes with enough width (the composition law). Width is not the canonical expansion.

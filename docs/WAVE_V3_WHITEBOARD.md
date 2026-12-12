# Wave V3 — Montana Whiteboard Ideas

**Working Brainstorm & Architecture Notes (December 2026)**  
**Status:** **Step 1 Gate PASSED** (`115bbcdb` on `wave-v3` — permutation operators on a shared Fourier simplex, completed from 70% partial tables by explicit group relations, compose to depth 32 under hard snap with `+89.6 / +93.4 pts` over unsnapped under $\sigma=0.10$ noise; see [`docs/V3_STEP1_PREREG.md`](V3_STEP1_PREREG.md)).  
**Active Next Step:** **Wave V3 Step 2 — Multi-Slot Binding on a Shared Bus** ([`docs/V3_STEP2_PREREG.md`](V3_STEP2_PREREG.md)).  
**Mandatory-Road Law:** All unverified whiteboard organs (§5–§7, §9–§10 below) remain explicitly **parked** until a measured failure in Step 2+ gives each organ a concrete job and a zero-GPU cutoff test.

---

## 1. Core Grounding & First-Principles Physics *(Active — Step 1 Law)*

### Unitary Evolution + Projective Measurement (Binding Spec)
- **Romeo (Unitary Exploration):** Performs continuous, norm-preserving, reversible linear transformations parameterized via sequences of Householder reflections. Romeo sweeps candidate hypotheses across high-dimensional space without altering vector magnitude or destroying phase history.
- **Juliet (Projective Measurement):** Performs discrete, non-linear, irreversible projective measurement via Autotune snap-per-hop and exact substitution verification. Juliet forces wave superpositions into verified discrete states or collapses failed hypotheses.
- **Fundamental Asymmetry:** Asymmetry is structurally built into the mathematical operators. While early conceptual models referenced symmetric electromagnetic waves (E/B field oscillation), physical realization strictly enforces continuous unitary exploration paired with discrete wave collapse.

### The Krebs Cycle Ratchet *(Empirically Verified in Step 1)*
- **Biological Mechanism:** Parallels cellular respiration, which couples 5 fully reversible biochemical reactions with 3 irreversible non-equilibrium thermodynamic checkpoints.
- **Cumulative Forward Drift:** Reversible continuous operations (Romeo) provide computational agility without premature commitment, while irreversible checkpoints (Juliet) lock down progress and prevent backsliding.
- **Metabolic Balance:**
  - **ATP (Notebook Banking):** Verified invariants and clean tokens are locked permanently into the Notebook scratchpad.
  - **CO₂ (Noise Venting):** Incompatible candidates, phase distortions, and arithmetic residuals are actively vented at the snap boundary.
- **Boundary Control:** Control belongs where commitment happens — any Pilot modulation belongs exclusively at the irreversible snap boundaries, keeping the intra-hop unitary manifold free from exterior interference. *(Limit of analogy: unlike Krebs, a proven contradiction can unwind a committed branch via backtracking/beam pruning.)*

---

## 2. The Wave V3 Network Stack *(Tier 1–2 Active in Step 2; Tier 3–4 Parked)*

The system decouples continuous signal propagation, packet addressing, macro routing, and line cleaning across a 4-tier abstraction stack:

| Tier | Layer | Wave V3 Mechanism | Status |
|---|---|---|---|
| **L1 (Physical)** | Shared Value Interface & Snap | `ConceptSimplex` wave-in/wave-out + Householder $O(D)$ operators + Juliet snap-per-hop | **Active (Step 1 Passed)** |
| **L2 (Link / Bus)** | Multi-Slot Addressing & Hygiene | Orthogonal Role Keys in disjoint subspaces (no scalar phase collision) + bus SNR hygiene | **Active (Step 2 Target)** |
| **L3 (Transport)** | Verification & Commit | Dual-key Notebook commit (Romeo binding + Juliet exact substitution proof) | **Active (Step 2 Target)** |
| **L4 (Session / Control)** | Multi-Couple Routing & Pilot | 5-couple square dance, 2 tables, bench couple, sawtooth + Kuramoto, 64-dim Pilot | **Parked (Mandatory-Road Law)** |

---

## 3. Phase-Locking & Tow-In Mechanics *(Step 1 Verified for Training Tow-In)*

### The Nazaré Wave Metaphor
At Nazaré, open-ocean swell travels at speeds impossible to match via paddle power alone; surfers use a motorized jet ski for tow-in acceleration to match the wave's phase velocity, releasing the tow rope only when locked into the fall line.

### Training Tow-In (Algebraic-Grammar Nursery Loss — Verified in Step 1)
- **Cold-Start Problem:** Randomly initialized Householder reflection trees trained on partial (70%) tables without group relations stall at random accuracy on held-out vertices (`A2_NoNursery`: `14.1%–14.7% ≈ 1/7`).
- **The Tow-In Phase:** Explicit group relations (inversion identity $T^{-1} T = I$, reflection involution $R^2 = I$, subgroup commutativity, and unsupervised centroid-set closure) pull the Householder matrices into alignment with the group presentation without touching held-out answer labels.
- **Dropping the Rope:** Once aligned (`99.6%–100.0%` held-out), the nursery loss is detached, operators are frozen into exact isometry ($\|T^T T - I\|_F \approx 3\times 10^{-6}$), and deep 32-step chains run without gradient assistance under hard snap.

### Inference Tow-In (Forerunner Pilot — *Parked*)
- **Impedance Matching:** Raw, unstructured query prompts exhibit low phase coherence relative to the internal bus manifold.
- **Pilot Injection:** A 64-dim Forerunner Pilot pulls raw input signals into the designated frequency band and turning radius, then steps back once active couples lock onto the fall line.

---

## 4. 2FA Composite Keys on the T256 Bus *(Active in Step 2 — Disjoint Planes Law)*

```text
Composite Key = [ Factor 1: Role Key + Log-10 Band ] ⊕ [ Factor 2: Prime Clock φ(t) ]
```

### Key Components
- **Factor 1 (Static / Structural):** Encodes the packet's slot/role identity and abstraction tier.
- **Factor 2 (Rotating TOTP):** Dynamic phase angle driven by prime-geared non-repeating clocks $\phi(t)$ for temporal ordering.

### Fixing the Factor Collision Bug (Disjoint Subspaces Ruling)
- **The Vulnerability:** Multiplying structural and temporal factors into a single scalar phase allows opposite phase errors to cancel (e.g., $+30^\circ$ role drift + $-30^\circ$ clock drift $= 0^\circ$ false match), enabling cross-talk and stale wave replays.
- **The Resolution:** Strict orthogonal decomposition — Factor 1 and Factor 2 live in **disjoint orthogonal subspaces** (direct sum $\oplus$ / orthogonal key planes, never summed into one phase). Matching requires independent resonance in both subspaces.

### Asymmetric Enforcement
- **Every Bus Read (Lightweight Orthogonal Check):** Standard reads verify resonance in disjoint subspaces at low cost.
- **Notebook Vault Door (Strict Hard 2FA):** Permanent commits require dual keys — **Key A:** Romeo's proposed binding + **Key B:** Juliet's exact zero-residual substitution proof (`CLAUDE.md §9`). Absence of either key aborts the commit.

---

## 5. Macro vs. Micro Axes, Ski Bindings & Two-Pass Sawtooth Annealing *(Parked)*

- **Micro Axis (Fixed Weights):** Universal Concept Tree and Transformation Tree shared across all breaths.
- **Boot-to-Binding Interface:** The standardized wave-in/wave-out protocol (`ConceptSimplex`) lets identical operators click into any concept node without bespoke translation layers.
- **Macro Axis (6 Pairs of Skis):** Pairwise sweeps over Understand ($U$), Model ($M$), and Solve ($S$) across 6 breaths: $(U\leftrightarrow M)$, $(M\leftrightarrow S)$, $(S\leftrightarrow U)$ × 2, anchored by Tier 7 ($2^3 - 1 = 7$).
- **Two-Pass Sawtooth Annealing:**
  - *Coarse Pass (Breaths 1–3, Downhill Skis):* High → Mid → Low temperature, low Kuramoto coupling for global topology and symmetry breaking.
  - *Fine Pass (Breaths 4–6, Slalom Skis):* High → Mid → Near-zero temperature, high Kuramoto coupling for tight consensus and exact numerical carries.

---

## 6. Execution Pattern — Map-Shuffle-Reduce & Branch Eviction *(Parked, Except Exact-Check Eviction)*

```text
[ Active Couples ] ──(Map)──> [ Candidate Wave Branches ]
                                      │
                                  (Shuffle) ──> [ T256 Bus Cross-Talk ]
                                      │
[ Banked Facts ] <──(Reduce)── [ Consensus + Juliet Snap & Exact Check ]
```

- **Bus SNR Scaling:** Signal fidelity scales as $\text{SNR} \approx D / K$, where $D$ is channel width and $K$ is the number of concurrently active wave packets.
- **Eviction Rule (Settled — Open Question 2):** Branch eviction happens **strictly at Juliet's snap boundaries** and is driven by **exact substitution residuals**, never soft scores or mid-rally interruptions. Collapsing failed branches lowers $K$ and immediately raises SNR for surviving candidates.

---

## 7. 5 Couples, 2 Tables of Mixed Doubles & Square Dance Rotation *(Parked — Except Strict Alternation)*

- **Ping-Pong Doubles (Strict Alternation — *Active Law*):** Romeo (continuous unitary step) and Juliet (discrete projective snap + verification) strictly alternate. Romeo–Romeo chaining accumulates linear/$\sqrt{n}$ drift; Juliet–Juliet chaining causes premature collapse.
- **2 Tables of Mixed Doubles *(Parked)*:** 4 active couples split across 2 tables for competitive proposal/challenge rallies.
- **5 Couples Prime Square Dance & Bench Couple *(Parked)*:** Deterministic partner rotation after each breath to prevent co-adaptation, with 1 passive bench couple reducing bus load $K$ while auditing cross-table telemetry for the Pilot.

---

## 8. Physical, Kitchen & Climbing Analogies

| Analogy | Wave V3 Mechanism | Architectural Takeaway |
|---|---|---|
| **Tension in the Rope (Belaying)** | Juliet's Coupling Loop | Steady dynamic tension — never short-rope Romeo (choking search) and never leave slack (unrecoverable multi-hop drift). |
| **Barndooring (Rock Climbing)** | Dimensional Collapse | Keep orthogonal Role Keys wide and anchored to Tier 7 so lateral phase control never collapses to zero. |
| **Directional Holds Rotate the Body** | Non-Commuting Householder Operators | Grabbing Hold A rotates the state, making Hold B reachable: $R_B R_A \neq R_A R_B$. Operator order defines reachability. |
| **Climbing Knots (Figure-8 / Bowline)** | Verified Notebook Bindings | Cinch tighter under downstream load, yet unwind with zero residual if a contradiction forces backtracking. |
| **Wheel Alignment (Biking)** | Exact Orthogonality ($T^T T = I$) + Snap | True the rim on every revolution; small phase residuals accumulate cumulatively (linearly / $\sqrt{n}$ under orthogonal maps) across 32 hops if unsnapped. |
| **TCP/IP Handshake (SYN / ACK)** | Bus Readiness Verification *(Parked)* | Confirm receiving couple is tuned to both Role Key and Prime Clock before cross-table handoffs. |
| **Threading a New Drawstring** | 64-Dim Forerunner Pilot *(Parked)* | Rigid low-dim guide leads high-dim state through narrow structural tunnels without snagging. |
| **Don't Crowd the Cutting Board** | Bus SNR Hygiene & Active Eviction | Keep active bus set $K$ tiny; move verified items to the Notebook immediately and sweep waste. |
| **Induction Cooking Range** | Zero-Waste Selective Resonance | Orthogonal targeting couples energy exclusively to resonant lanes, leaving non-target lanes cold. |
| **The Conductor** | 64-Dim Pilot Strict Guardrail *(Parked)* | Sets tempo and boundaries — never plays an instrument or emits answer tokens. |
| **Combination Lock** | Ordered Non-Commuting Chains | Right operators in the wrong order still fail to unlock. |
| **Berries in a Basket** | Sampling Without Replacement | Every certified fact or pruned branch updates the remaining candidate space immediately. |
| **Ants Around Right Angles** | Distributed Local Negotiation *(Parked)* | Local feedback clears tight constraints without an omniscient planner. |
| **Squishy Toy Rebound** | Elastic Restoring Force (Unitary + Snap) | Small perturbations deform the wave temporarily, then snap-per-hop rebounds it to its exact centroid. |
| **Sharper Snow Crystals When Colder** | Temperature Annealing ($T \to 0$) | Cooling turns soft superpositions into razor-sharp discrete answers. |
| **Bike Tire Studs Gunked with Snow** | Snap-Per-Hop & Cutting-Board Hygiene | Even exact Householder operators ("studs") lose traction if the wave state packs with stale noise. |
| **Knowing Your Bridge Partner** | Co-Adaptation vs. Rotation *(Parked)* | Universal wave-in/wave-out protocol decouples couples from partner-specific dialects. |
| **The Circle Game (Joni Mitchell)** | Cyclical Machinery, Forward Progress | Fixed weights spin cyclically while verified Notebook facts advance strictly forward. |

---

## 9. Geometry, Lenses & Tree Training Dynamics *(Parked)*

- **Saddle Point / Pringle Chip (Hyperbolic Paraboloid):** Upward curvature in the lockdown axis and downward curvature in the exploration axis prevent stalling in local minima.
- **Conformal Zooming (Stretch, Don't Tear):** Scale changes across the Log-10 clock preserve phase angles without tearing relational structure.
- **Root-First Directional Early Losses:** Early breaths only need directional correctness down the right branch; sharp precision penalties belong on the final fine pass.
- **Tree Depth = Breath Count & Asymmetric U/M/S:** Harder problems spend extra breaths in $U \leftrightarrow M$ before entering $S$.
- **Snow Plow Flags:** Explicit OOD boundary markers defining safe manifold limits and refusal walls.
- **Beam Search / MCTS & Head Partitioning:** Romeo expands candidate branches; Juliet scores and prunes with exact verification rollouts.

---

## 10. Wave V4 / Long-Term Systems Horizon *(Parked)*

- **Radio Multiplexing & Musical Keys:** Orthogonal frequency stations carrying independent streams without cross-talk.
- **Sparse Concept Fingerprints ("MJ" Identification):** High-contrast orthogonal fingerprints preventing neighbor blur across hops.
- **Memory Caching Hierarchy (L1 / L2 / L3):** L1 = active cutting board (small working set $K$); L2 = Notebook (verified session facts); L3 = frozen Two Trees (long-term structural weights).
- **Prefill vs. Decode Mapping:** Prefill = parallel Entry Prism + Coarse Pass; Decode = sequential fine-pass hops + snap-per-hop execution.
- **Replay Buffer:** Bank verified trajectories and informative near-misses for Nursery training.
- **Nordic Pulse / Kayak Telemetry Dashboard:** Single-page Pilot/human observability over SNR, residuals, and active branches (strictly under the Goodhart fence: telemetry is read, never trained as a target).
- **Craft & North Star:** Cross-model adversarial review (Gemini + Claude); keep the second paper bigger than the first; *"Vibe coding AGI: it should be fun, not serious."*

---

## 11. Open Whiteboard Questions

1. **Cross-Table Handoff Mechanics *(Premature — parked until 2 tables earn entry)*:** Explicit pull/ACK protocol vs. asynchronous orthogonal broadcast on the T256 bus.
2. **Bus Eviction Timing — SETTLED:** Evictions synchronize **strictly with Juliet's discrete projective snap boundaries** and are governed by **exact substitution verification** (honoring both the Krebs boundary-control rule and `CLAUDE.md §9`'s bridge rule). Mid-rally Pilot eviction is ruled out.
3. **Table Functional Specialization *(Premature — parked until 2 tables earn entry)*:** Hierarchical macro/leaf table split vs. symmetric competitive rallies across hypotheses.

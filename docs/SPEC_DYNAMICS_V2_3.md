# Project Mycelium V2.3: Pure Differentiable Wave-Physics Contract (`SPEC_DYNAMICS_V2_3.md`)

*Frozen, implementation-ready engineering contract for **Mycelium Wave (V2.3)**.*

> * **Project Deadline:** **July 6, 2027** (Mycelium V2.3 Wave-Physics Solver; V1 symbolic-solver ledger remains pinned to December 25, 2026).
> * **Hardware Target:** AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, 32 GB GDDR6).
> * **Stack Mandate (Minimal AMD Code / Maximal tinygrad):** Minimize vendor-specific AMD code (zero ROCm/HIP/rocBLASLt/PyTorch boilerplate) and maximize pure, portable tinygrad tensor code running natively through tinygrad's AM driver (`DEV=PCI+AMD`).

## 0. Scope, Explicit Split & "Pure Differentiable" Definition

> * **Mycelium V1 (Frozen Contract):** Neuro-symbolic *"neural proposes, symbolic disposes"* (`csp_core.py` in the inference path) targeting the December 25, 2026 MATH-500 ledger.
> * **Mycelium V2.3 (This Document):** A clean, separate scientific bet—a **pure differentiable wave-physics solver** with **zero `csp_core.py` in the inference path**.
> * **Training-Time Oracle:** `csp_core.py` is retained strictly as an offline **training-time oracle** to generate ground-truth final answers, intermediate derivation labels, operator targets, and evaluation checks without entering the inference graph.
> * **Definition of "Pure Differentiable":** Every operation in the forward pass has a defined, non-degenerate gradient. Any Straight-Through Estimator (STE) must be explicitly listed and justified in the STE Ledger (Section 1G).

## 1. Core Architectural & Mathematical Contract

### A. Custom `ComplexTensor` Contract (tinygrad-Native)

Because tinygrad has no native complex dtype, all complex-plane operations are standardized on a thin `ComplexTensor` wrapper designed for clean `@TinyJit` fusion and automatic `get_parameters()` discovery:

> * **Storage:** Two real `tinygrad.Tensor` attributes (`re`, `im`) of identical shape and dtype (`float32` default)—no trailing `[..., 2]` dimension.
> * **Core Primitives:**
>   * `conj()` -> `ComplexTensor(re, -im)`
>   * `H` (conjugate transpose) -> `ComplexTensor(re.transpose(-1, -2), -im.transpose(-1, -2))`
>   * `abs2()` -> `re * re + im * im`; `abs(eps=1e-6)` -> `(re * re + im * im + eps).sqrt()`
>   * `phase()` -> `im.atan2(re)` (or unit phasor `(re / abs, im / abs)` to avoid branch cuts)
>   * `from_polar(r, theta)` -> `ComplexTensor(r * theta.cos(), r * theta.sin())`
> * **Complex Matmul (`@`):** Implements Gauss's 3-matmul trick (`P1 = A_r B_r`, `P2 = A_i B_i`, `P3 = (A_r + A_i)(B_r + B_i)`, giving `re = P1 - P2`, `im = P3 - P1 - P2`), with a `use_gauss=True` toggle to benchmark against naive 4-matmul under `@TinyJit`.

### B. Exact Unitarity via MZI Mesh (No Matrix Inverse)

Because tinygrad has no built-in `linalg.inv` or `linalg.solve`, Transformation operators $U$ are parametrized directly as a unitary mesh of $2 \times 2$ Mach-Zehnder Interferometer (MZI) rotations:

> * **Pure Elementwise + Reshape Ops:** Each mesh layer pairs channels $(p, q)$ and applies a learned $2 \times 2$ unitary block parametrized by $(\theta, \phi)$:
>   $$T(\theta, \phi) = \begin{pmatrix} e^{i\phi}\cos\theta & -\sin\theta \\ e^{i\phi}\sin\theta & \cos\theta \end{pmatrix}$$
> * **Day-1 Butterfly MZI + Final Diagonal Phase Layer:** Uses radix-2 butterfly pairings (strides $1, 2, 4, \dots, D/2$ across $\log_2 D$ stages, optionally repeated for `n_passes` passes) followed by a learned diagonal phase screen $e^{i\psi_k}$ per channel. Gives full all-to-all mixing in $O(D \log D)$ ops, exact unitarity by construction, zero matrix inversion, and 1-to-1 photonic mapping.
> * **Fallback:** Dense Cayley via Newton-Schulz inverse iteration on $(I + A)$ (well-conditioned since every eigenvalue satisfies $|1 + i\lambda| \ge 1$) is retained only as an optional fallback.
> * **Optimizers:**
>   * **Complex Muon (`X X^H`):** Applied to 2D complex projection updates via Newton-Schulz orthogonalization using the conjugate transpose ($G G^H$).
>   * **Complex-Coupled AdamW:** Applied to 1D parameters, MZI phase angles ($\theta, \phi, \psi$), embeddings, and physics dials ($\omega_h, \sigma_h, K_h$). Shares a single variance $v_t$ from $|g|^2 = g_{\text{re}}^2 + g_{\text{im}}^2$ so `re` and `im` scale identically with zero phase shearing. **Zero weight decay on MZI angles** ($\theta, \phi, \psi$).

### C. Strang Splitting & Diagonal Damping (Heaviside Distortionless / Riemann-Silberstein)

State evolution across each beat uses second-order Strang splitting on the Riemann-Silberstein dynamical field $\mathbf{F} = \mathbf{E} + i c \mathbf{B}$ (Romeo/Juliet as conjugate wave pair, never overloading `re`/`im` as Concepts vs. Operators):

$$z(t + \Delta t) = U_{\text{half}} \cdot \exp(-\sigma_\ell \Delta t) \cdot U_{\text{half}} \cdot z(t)$$

> * **Conservative Half-Steps ($U_{\text{half}}$):** Executed directly by Butterfly MZI unitary operators (strictly norm-preserving).
> * **Diagonal Dissipative Step ($D$):** $D$ is strictly diagonal—one damping rate $\sigma_\ell \ge 0$ per frequency lane—so $e^{-D\Delta t}$ is a single elementwise `(-sigma * dt).exp()` multiplying both `re` and `im` identically (Heaviside's distortionless condition $\sigma/\varepsilon = \sigma_m/\mu$: pure exponential energy cooling with zero phase dispersion).

### D. Learned Spectral Entry Prism (Ordered & Semantically Anchored)

> * **Spectral Band Split (No Position-FFT):** Replaces position-axis 1D FFT with **4 learned spectral projections** ($P_0 \dots P_3$) mapping inputs into the spectral lanes, regularized by a band-orthogonality penalty.
> * **Coarse-to-Fine Ordering (Matryoshka Truncation):** Bands $0 \dots k$ alone are trained to solve progressively coarser targets that vary across the dataset (e.g., on arithmetic: digit count, leading digit, parity, or sign—never a constant class like "integer").
> * **Explicit Concept vs. Transformation Split (No Magic I/Q):** Concepts ($z$) and Transformations ($U$) are produced by explicit learned projections trained with a **contrastive separation loss against synthetic operator labels** from the training-time oracle.
> * **Launch Phase & Tier 7 Anchor:** Band 0 initializes the stationary **Tier 7** anchor and writes immutable premises into the Premise Bank. Each lane receives a learned unit-phasor launch angle $e^{i\phi_{h,0}}$ and initial tangential velocity $\|\Delta z_0\| \ge v_{\min}$.

### E. Decoupled Confidence Scalar & Intermediate Oracle Supervision

> * **Separation of Energy and Confidence:** Bus amplitude $|z|$ is regulated by per-lane Automatic Gain Control (AGC). Every Cutting Board slot and Notebook row carries a **decoupled scalar confidence** $c_i \in [0, 1]$ untouched by AGC.
> * **Multi-Level Supervision of $c_i$:**
>   * **Exit-Level $c$:** Supervised against final exact-match correctness via Brier score / BCE.
>   * **Slot & Notebook-Row $c_i$:** Supervised against intermediate derivation labels generated by the offline oracle, turning soft backtracking into a directly trained behavior.

### F. Log-Space Annealed BP, Origin-Safe Velocity Floor & Gradient Highway

> * **Log-Space Damped BP:** Juliet's annealed Belief Propagation runs in **log-space** with message damping tied directly to $\sigma_\ell(k)$ to prevent numerical blowup as temperature $\tau$ cools.
> * **Origin-Safe Smooth Velocity Floor:** Because rotating $z$ by $\theta$ yields $\|\Delta z\| = 2|\sin(\theta/2)|\|z\|$, rotation alone stalls if damping drives $\|z\| \to 0$. The velocity floor is therefore enforced jointly by a **smooth rotation floor ($U_{\text{half}}$)** plus an **AGC minimum energy floor ($r_{\min}$)** anchored by the **Tier 7 pilot light**—preventing near-zero division NaNs and origin stalls.
> * **Backward Gradient Highway:** Log **per-beat gradient norms from Day 1**, cap $\sigma_{\max}$ during early training, and route an unobstructed gradient highway through the append-only Per-Breath Notebook.

### G. Calibrated Exit Bookend & Explicit STE Ledger

> * **Calibrated Exit & Refusal Gate:** Aggregates Tier 7 and the Per-Breath Notebook into a readout + refusal gate driven directly by calibrated $c$, tuned on a held-out risk-coverage curve.
> * **Soft Eviction (No Hard Cutoff):** Cutting Board eviction uses a **soft multiplicative gate** weighted by $c_i$ (annealed sharper late in training) so suppressed slots retain gradients and can recover.
> * **Permitted STEs:** Only the **Tree chamber cracking-pressure slit valves** use an explicit Straight-Through Estimator (with elastic zero-bias reset between breaths). *(Deferred until after Day-1 arithmetic benchmark.)*

### H. Photonic-Native vs. Electronic Boundary

> * **Photonic-Native Ops:** Butterfly/Clements MZI unitary meshes, 4-band wavelength-division multiplexing, linear wave interference, and conservative ring-resonator transport ($U_{\text{half}}$).
> * **Electronic Ops:** Per-lane AGC (including $r_{\min}$ floor), confidence $c_i$ sigmoid/calibration, log-space BP normalization, STE slit valves, and the 64-dim Mini-Breathing Pilot.

## 2. Resolved Clock & Memory Architecture

### A. Clock Geometry: T6 (Per-Breath) / T8 (Per-Beat)

> * **T6 ($60^\circ/\text{tick}$ — Once Per Breath):** Period = 24 beats (6 breaths = one full $360^\circ$ orientation cycle).
> * **T8 ($45^\circ/\text{tick}$ — Once Per Beat):** Period = 8 beats (3 full cycles across 24 beats).
> * **24/24 Unique Addresses & Alignment Gates:** Because T6 indexes the breath (`breath_idx` in `0..5`) and T8 indexes the beat within it (`beat_idx % 8`), all 24 beats have unique `(T6, T8)` phase addresses with clean `(0°, 0°)` closure at Beat 24. Shared alignment gates land at **Beats 0 and 12** ($0^\circ$ and $180^\circ$).
> * **T9 Ablation Switch:** Optional config flag (`fast_clock=9`) if coprime phase dithering is ever tested.

### B. Memory Split: Cutting Board `(16, D)` + Append-Only Notebook `(6, D)`

| Organ | Static Shape | Decay | Write / Evict Policy | Role |
| :--- | :--- | :--- | :--- | :--- |
| **T256 Phasor Bus** | `(B, 256)` complex | Geometric ($\gamma$) | Continuous wave flow | Active Romeo/Juliet interference |
| **Cutting Board** | `(B, 16, D) + c` | Soft-gated by $c_i$ | Repulsive packing + soft Raspberry Purification | High-turnover workspace |
| **Premise Bank** | `(B, 4, D)` | Zero ($\gamma = 1.0$) | Written once at Entry | Immutable given problem facts |
| **Per-Breath Notebook** | `(B, 6, D) + c` | Zero ($\gamma = 1.0$) | **Append-only** at Beat 4 of Breath $k$ | Auditable proof log, trained soft backtracking (via $c_k$), and 24-beat gradient highway |
| **Tier 7 Key Chain** | `(B, 16, 512)` | Zero | Soft-updated on chamber crack / Beat 4 | Fast conjugate-lookup header ring |

## 3. V2.3 Compile Table (Analogy -> Op -> Knob -> Metric -> Unit Test)

*Every row maps directly to a pure tinygrad operation and automated unit test.*

| Analogy / Concept | Concrete tinygrad Op | Knob / Hyperparam | Telemetry Metric | Unit Test / API Contract | Day-1 Scope |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Complex Tensor Core** | `ComplexTensor(re, im)` + Gauss 3-matmul | `use_gauss` | Matmul error vs 4-matmul | `test_complex_matmul`: max abs diff vs naive 4-matmul < 1e-5; `get_parameters()` finds `re` & `im`. | **Active** |
| **Strang Split (MZI + Diag)** | $U_{\text{half}} \cdot \exp(-\sigma_\ell \Delta t) \cdot U_{\text{half}}$ | $\Delta t, \sigma_\ell(k)$ | Energy drift $|\Delta E_{\text{cons}}|$ | `test_strang_conservative`: with $\sigma_\ell = 0$, $\|z\|_2$ preserved within 1e-5. | **Active** |
| **Butterfly MZI Unitarity** | Radix-2 butterfly mesh of $2\times 2$ $T(\theta,\phi)$ + final diag phase $e^{i\psi}$ | `n_passes` | Unitarity error $\|U^H U - I\|_F$ | `test_mzi_unitary`: $\|U^H U - I\|_F < 1\text{e-}5$ before & after grad step; zero matrix inverses; zero weight decay on angles. | **Active** |
| **Push Bottom, Pull Top** | Unitary $60^\circ$ T6 rotation around Tier 7 | $\omega_h$ | Tier 7 drift $\|\Delta z_7\|$ | `test_t6_anchor`: 6 T6 ticks return state to start; $\|\Delta z_7\| < 1\text{e-}5$. | **Active** |
| **Scissors Lead-Lag** | Learned/dynamic phase offset $\Delta\phi_{RJ}$ | `phi_rj_init` | Harmony $H$, $\Delta\phi_{RJ}$ | `test_lead_lag`: learned $\Delta\phi_{RJ}$ stays $> 10^\circ$ and receives non-zero grad. | **Active** |
| **Complex Muon (`X X^H`)** | Newton-Schulz on $G G^H$ for 2D complex weights | `ns_steps`, `lr` | Update singular value spread | `test_muon_complex`: quintic NS spectrum in `[0.5, 1.5]` (or `[0.8, 1.2]` cubic); zero NaNs. | **Active** |
| **Complex-Coupled AdamW** | Shared $v_t = \beta_2 v_{t-1} + (1-\beta_2)\|g\|^2$ | `lr`, $\beta_1, \beta_2$ | Phase shear $|\angle m_t - \angle \Delta w|$ | `test_adamw_phase`: with weight decay = 0, update phase matches momentum $m_t$ within 1e-6 rad. | **Active** |
| **Rainbow Entry Prism** | 4 learned bands + Matryoshka truncation + contrastive sep | `sep_wt`, `matryoshka_wt` | Band overlap & coarse acc | `test_prism_ordered`: off-diag overlap < 0.15; Band 0 beats chance on varying coarse labels (parity/sign/digits). | **Active** |
| **Poincaré Foveal Lens** | $SU(1,1)$ Möbius viewport map on Cutting Board | `zoom_center`, `r_max` | Inversion error / NaN count | `test_mobius_invertible`: $f^{-1}(f(z)) \approx z$ within 1e-5; Tier 7 untouched. | *Deferred* |
| **Water vs. Mayo Valve** | Elastic STE slit-valve threshold with zero persistent bias | `crack_thresh`, `hyst` | Post-reset valve bias | `test_valve_elastic`: after breath reset, zero-input valve output is identically 0.0. | *Deferred* |
| **Helmholtz Car Windows** | Per-lane AGC decoupled from confidence $c$ | `agc_cap` | Peak-to-RMS bus ratio | `test_agc_decoupled`: bus RMS $\le \text{agc\_cap}$ while confidence $c$ is unchanged. | **Active** |
| **Pilot Light / Bike Floor** | Smooth rotation floor + AGC min energy $r_{\min}$ | $v_{\min}, r_{\min}$ | Min $\|z\|$, min $\|\Delta z\|$ | `test_velocity_floor`: near-origin input ($\|z\| = 1\text{e-}6$) produces zero NaNs and maintains $\|z\| \ge r_{\min}$, $\|\Delta z\| \ge v_{\min}$. | **Active** |
| **Wrench Torque Limits** | Pilot actuation $\Delta u = \tanh(u) \cdot \text{max\_slew}$ | `max_slew` | Max $|\Delta\sigma|$, $|\Delta K|$ | `test_pilot_torque`: every Pilot lever delta strictly satisfies $|\Delta u| \le \text{max\_slew}$. | *Deferred* |
| **Hash Collision / Cubbies** | Angular repulsion on `(16, D)` Cutting Board | `repel_wt` | Min phase gap $\arccos(\|\langle a,b\rangle\|)$ | `test_repulsive_packing`: starting from deliberately collided slots, min phase gap exceeds $15^\circ$ within 4 beats. | **Active** |
| **Soft Raspberry Purification** | Soft $c_i$-gated Cutting Board + append-only Notebook | `c_temp` | Grad ratio & slot Brier loss | `test_notebook_grad`: $\|\nabla_{\text{breath } 0}\| / \|\nabla_{\text{breath } 5}\| \ge 1\text{e-}2$ under max damping; slot $c_i$ receives oracle grad. | **Active** |
| **T6 / T8 Temporal Gearbox** | T6 (per-breath) + T8 (per-beat) | `fast_clock=8` | Unique phase count | `test_clock_closure`: 24/24 unique `(T6, T8)` states; shared gates at Beats 0 & 12; Beat 24 closes at `(0, 0)`. | **Active** |
| **Saddle-to-Bowl Cascade** | Per-couple closure schedule (Downhill -> Slalom) | `cascade_t[0..3]` | Per-couple $\sigma_h(k)$ | `test_bowl_cascade`: $\sigma_0 > \sigma_3$ on Breaths 2–4; Premature Bowl triggers $\Delta\sigma < 0$. | *Deferred* |
| **Calibrated Exit / Refusal** | Brier-trained $c$ readout + refusal gate | `refuse_thresh` | AURC & ECE | `test_refusal_aurc`: AURC beats random refusal; ECE < 0.05 on val set. | **Active** |

## 4. Day-1 Falsification Test (Radeon AI PRO R9700 — Brittle Arithmetic)

Before scaling V2.3 to MATH-500 prose, run a fast, pure-tinygrad synthetic benchmark to test whether the wave-physics solver can lock exact digits without `csp_core.py`:

> * **Matched Baseline:** Compare directly against a **same-parameter-count Transformer (or LSTM) unrolled 24 steps** on the identical dataset and compute budget.
> * **Encoding:** Use **little-endian digit order** (least significant digit first) for all carry-bit tasks.
> * **Task Suite (Synthetic, Zero-Prose):**
>   1. **Native Rotation Control:** Modular addition `(a + b) mod m` (native phasor multiplication—sanity check).
>   2. **True Wave Computation:** Modular affine `(a * b + c) mod m` (the `+ c` prevents reduction to a discrete-log rotation, testing genuine wave computation).
>   3. **Multi-Step Linear Equations:** `a * x + b = c` (integer solutions, signed—provides varying coarse targets for Band 0).
>   4. **Carry-Bit Kill Signal & Length Generalization:** Multi-digit multiplication (train on 2-digit × 2-digit; test on held-out 2-digit and **3-digit length generalization**).
> * **Pass Bar (Plain ASCII):**
>   * In-distribution exact-match accuracy: `> 95%`
>   * Length generalization (3-digit): competitive with or superior to the matched 24-step baseline
>   * Calibrated refusal (Brier-trained `c`): precision `> 99%` on accepted answers, `ECE < 0.05`
>   * Per-beat gradient health: `||grad_breath_0|| / ||grad_breath_5|| >= 1e-2`
> * **Kill / Pivot Signal:** If carry-bit accuracy or 3-digit length generalization plateaus well below the matched baseline despite passing all Section 3 unit tests, pivot to a dedicated discrete ALU/register head rather than pure phase locking.

## 5. Day-1 Minimal Scope Addendum (2026-12-03)

* **Isolated branch:** `wave-v2` (branched from `main`; V1 ledger and `main` untouched).
* **Active Day-1 modules (`mycelium/wave/`):** `ComplexTensor`, Butterfly MZI + final diagonal phase layer, symmetric Strang step `U · D · U` (zero weight decay on MZI angles), Complex Muon + Complex-Coupled AdamW, T6/T8 Clock, Spectral Entry Prism, AGC + origin-safe velocity floor, Cutting Board + Premise Bank + append-only Notebook, oracle-supervised $c_i$, Calibrated Exit gate, and the 4-task mixed-length arithmetic benchmark + matched 24-step baseline.
* **Explicitly deferred until Day-1 arithmetic numbers land:** 64-dim Mini-Breathing Pilot, Dual Trees & STE slit valves, Poincaré/Möbius lenses, and the 4-couple Saddle-to-Bowl cascade.

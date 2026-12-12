# Wave V3 Silhouette Road: is the step type the shared cause of the two shtuka legs? (Pre-Registration)

**Pinned:** 2026-12-12, before any S3-Sil / S3-SilP training or read. **Authors:** Claude (draft, code) · Bryce (the idea, the word: "word given for the whole queue").
**Base:** the `S3-Ctrl` recipe exactly (`docs/V3_STEP3_PREREG.md`; `scripts/run_wave_v3_step3.py`): student word states, natural TRAIN 5,337, 3,000 steps, bs 64, dropout 0.20, wd 1e-2, label smoothing 0.05, lr 1e-3 → 5e-5 cosine.
**Rule:** bars are read at the final step only, on seeds 2026 and 2027, and do not bend after the read.
**Theory line served:** CLAUDE.md §8, "U-Net per cycle … the silhouette of the dancer (segment + classify) at the bottleneck", read with Bryce's 2026-12-12 reframe: *the silhouette is the shared cause the shadows come from*, not only a segment-and-classify readout; and §8 "phase binding is a network switch".

---

## 0. What is already measured (zero GPU, artifacts committed)

- **The legs couple** (`docs/V3_STEP3D_PREREG.md` §6.5): at k = 0 (no cascade), op-correct (U) and pointers-correct (M) have OR ≈ 3.0–3.3.
- **Most of it lives in the items** (§6.6): U from one model and M from an independently trained one still gives OR ≈ 2.4.
- **A small model-owned share is real** (`scripts/eval_wave_v3_ums_coupling_baseline.py` → `docs/artifacts/wave_v3_ums_coupling_baseline.json`; paired item bootstrap, 2,000 draws, seed 20261212):
  - pooled over S3-Ctrl + S3-A (4 within, 6 cross pairs): within/cross ratio **1.30 [1.17, 1.44]**, SE(log) 0.053.
  - **S3-Ctrl alone (the comparator for this registration): 1.33 [1.15, 1.54]**, SE(log) 0.076; within OR 3.16, cross OR 2.38.
  - **Correction to §6.6** (Claude's own read): "not demonstrated at n = 1,012" came from comparing overlapping per-pair CIs, which is not a paired test. The paired pooled read demonstrates a model-owned coupling of about 1.3×. It is small; the items still own about three quarters on the log scale.
- **Why it is small, structurally** (`mycelium/wave_v3/romeo_gsm.py`, `decode_steps_from_mem`): the op logits and both pointer queries are read **in parallel** from the same decoder state `s`. The current step's op choice never reaches the pointer query (only the previous ops enter `s`). There is no road from "what kind of step is this" to "which operands go with it". Whatever coupling the model owns leaks through the shared `s`.
- **The largest failure cell is U1M0** (op right, pointers wrong): S3-Ctrl P(M | U=1) at k = 0 is **0.457 / 0.458** (n(U=1) = 674 / 672, SE 1.9 pts per seed); P(M | U=0) is 0.219 / 0.203.

## 1. The organ (built, CPU-verified; `mode="sil"`)

**S3-Sil = S3-Ctrl + the silhouette road.** Each step's own committed type (hard argmax of its op logits, detached) rotates both pointer queries by a learned per-type phase, 64 complex planes per query (`sil_phi_a`, `sil_phi_b`, each N_OPS × 64). The type selects which phase channel of the keys the query can read: the switch. Keys are not rotated.
- **Mandatory road (2026-09-08 law):** every pointer query passes through the rotation; there is no bypass and no gain. The per-type phases are initialized uniform on [−π, π], so the switch is ON from birth; removing it requires learning equal phases for all types.
- **Hard and detached:** the same computation runs in training and at evaluation (no train/eval mismatch), and the pointer loss sends no gradient into the op head. Any coupling it creates runs forward, through the type, which is the hypothesis.
- **Cost:** +640 parameters (1,154,181 → 1,154,821, +0.06%).
- **CPU verification (2026-12-12):** the S3-Ctrl path is byte-identical (same param count as banked S3-Ctrl; same op logits for the same seed); the oracle override with the model's own type reproduces the default exactly; gradients reach the phases; the op head receives none from the pointers; the placebo differs.

**S3-SilP (placebo, `mode="silp"`)**: identical, except the type comes from a **different item** in the batch (roll by one). Same parameters, same rotations, same statistics of types; no shared cause. It attributes any gain to the item's own type rather than to rotation capacity or regularization.

## 2. Arms

| Arm | Seeds | Role |
|---|---|---|
| S3-Ctrl | 2026, 2027 | **banked** comparator (`results/wave_v3_step3_S3_Ctrl_seed202{6,7}.json`); same recipe, same code path, not re-run |
| **S3-Sil** | 2026, 2027 | the silhouette road |
| **S3-SilP** | 2026 | placebo (attribution) |

## 3. Reads (all on GSM8K TEST, n = 1,012, k = 0 steps, the §6.5 matcher `_match_step`)

- **ratio(arm)** = exp(mean within-model log OR − mean cross-seed log OR), using the arm's two within pairs (U and M from the same model) and its two cross pairs (U from one seed, M from the other).
- **Δ** = log ratio(S3-Sil) − log ratio(S3-Ctrl), with a paired item bootstrap (2,000 draws, seed 20261212).
- **P(M | U=1)** per model at k = 0.
- Standard: TEST_step_op, TEST_step_ptr, TEST_step_all, TEST_ans.

## 4. Bars

| Bar | Pass condition |
|---|---|
| **SIL-B1 shared cause** | ratio(S3-Sil) **≥ 1.60** AND the Δ bootstrap 95% lower bound **> 0** |
| **SIL-B2 the right direction** | mean P(M \| U=1)(S3-Sil) − mean(S3-Ctrl) **≥ +4.0 pts**, AND both S3-Sil seeds above the S3-Ctrl mean |
| **SIL-B3 non-inferiority** | mean TEST_step_all(S3-Sil) ≥ mean(S3-Ctrl) − 1.0 pt, AND mean TEST_step_ptr(S3-Sil) ≥ mean(S3-Ctrl) − 1.0 pt |
| **SIL-B4 attribution** | P(M \| U=1)(S3-Sil 2026) − P(M \| U=1)(S3-SilP 2026) **≥ +3.0 pts** |

**The claim "the step type is a shared cause that helps" needs B1 + B2 + B4, with B3 holding.**

**Why B1 alone proves nothing (pinned before the read):** a hard type switch creates coupling mechanically. When the op is wrong, the query reads the wrong type's channel, so P(M | U=0) can fall, which raises the OR without helping anything. B2 (pointers improve where the type is right) and B4 (it is the item's own type) are the bars that carry the claim.

**Arithmetic:** ratio SE(log) ≈ 0.076 per arm, so Δ's SE is about 0.1 or less (paired); 1.60 against the 1.33 comparator is a log gap of 0.185. B2: the SE of a two-seed mean difference is about 1.9 pts (less, paired on items), so +4.0 pts is about 2 SE, and the both-seeds clause guards a lucky seed (THE NUMBER law).

**Honest prior:** B1 PASS (partly mechanical, as above). B3 PASS. **B2: lean FAIL.** Step 3 found no organ effect at this data scale (S3-A = S3-Ctrl), and 3S says data is the lever. A pass would be the first organ to move the U1M0 wall. B4 follows B2.

## 5. Mechanism read (reported, not barred)

- **The oracle silhouette:** decode S3-Sil with the **gold** op type as the silhouette (`sil_type` override) at k = 0, keeping its own pointers. Report P(M | oracle type) − P(M | own type) on k = 0 steps. **Prediction:** ≥ +5 pts. Near zero would mean the road is not used: the type does not condition the operands even when it is right.
- Placebo ratio (one seed, within-model OR only), reported beside S3-Sil 2026 and S3-Ctrl 2026.

## 6. Kill and next form (patience charter: a FAIL closes the form, never the line)

- **B1 FAIL, or B2 < +1.0 pt** → the decoder-side op-type phase switch closes. **Next form (named, not registered):** the silhouette at the reader. Segment and classify the step span *before* decoding (the U-Net bottleneck form in CLAUDE.md §8), so that the operand query is built from the classified span rather than from a type label alone.
- **B1 + B3 pass, B2 between +1.0 and +4.0** → a twin on seed 2028 before any claim.
- **B2 passes, B4 fails** → the gain is rotation capacity or regularization, not the shared cause; reported as such.

## 7. Scope fences

- **Step 3D is untouched.** This registration runs on natural TRAIN only (the D0 data), so it neither enters nor contaminates the Step 3D data arms (`V3_STEP3D_PREREG.md` §5: "organs do not enter this step"). If D3 passes, re-reading the silhouette on the D3 data is a separate registration.
- The diagnostic register (Goodhart fence) is unaffected: no coupling statistic enters any loss.
- **Disclosure added before any read (Claude, 2026-12-12 ~10:10): the S3 chassis carries feed-forward MLPs** (`ff1_w`/`ff2_w` in every
  encoder and decoder block; d_ff 256). Under THE NO-MLP RULING (10-29) an MLP arm is a measurement control, never built forward. This
  registration therefore measures whether the silhouette road works **on the control chassis**. Whatever the verdict, carrying it forward
  needs an MLP-free chassis; that conflict is flagged to Bryce, not resolved here.

---

## 9. Registration 2, Spark 1: inverse ops turn the dial backward (pinned 2026-12-12 10:06, before the §8 read)

**Idea (Bryce's combination lock):** subtraction is addition turned backward and division is multiplication turned backward: φ(−) = −φ(+),
φ(÷) = −φ(×) (the conjugate mirror rule applied to the op types). **S3-SilT** = S3-Sil with only (+, ×, STOP) phases free and the inverse
ops their conjugates: +384 parameters instead of +640 (`mode="silt"`; CPU-verified exact mirrors).

**9.1 Zero-GPU read first (`scripts/eval_wave_v3_silhouette_conjugacy.py`, on the S3-Sil checkpoints):** did the FREE phases discover it?
A rotation common to all types is absorbed by the query projection, so the gauge-invariant form is, per plane,
c = cos((θ+ + θ−) − (θ× + θ÷)), compared with the two other pairings of the four ops. **Prediction: NO** (mean c of the conjugate pairing
not above both alternative pairings by ≥ 0.2). Uninformative if the phases barely moved from their seeded init (mean move < 0.1 rad).

**9.2 Fire rule:** S3-SilT (seeds 2026, 2027; same recipe) fires after the §8 verdict **unless SIL-B3 fails** (the road harms the reader);
tying phases on a harmful road is not informative.

**9.3 Bars (S3-SilT against S3-Sil):**
| Bar | Pass condition |
|---|---|
| **T-B1 equivalence** | \|mean TEST_step_all(SilT) − mean(Sil)\| ≤ 1.0 pt AND \|mean P(M \| U=1)(SilT) − mean(Sil)\| ≤ 2.5 pts |
| **T-B2 inverse-op transfer (directional)** | on k = 0 steps whose gold op is − or ÷ (TEST n = 331), mean P(M \| U=1)(SilT) − mean(Sil) ≥ +5.0 pts, both seeds above Sil's mean |

**Power, stated before the read:** T-B2 has about 165 U=1 steps per seed, SE about 3.9 pts per seed, so +5 pts is about 1.3 SE: **underpowered**;
a pass is suggestive, a miss is not a refutation. T-B1 is the real test: the lock's structure is "earned" if it costs nothing with fewer free phases.
**Prediction:** T-B1 PASS, T-B2 FAIL.

## 8. Verdict

### 8.1 Verdict (2026-12-12 10:24; `scripts/eval_wave_v3_silhouette_verdict.py` → `docs/artifacts/wave_v3_silhouette_verdict.json`): **B1 FAIL, B2 FAIL, B3 PASS, B4 PASS → the decoder-side form CLOSES** (§6 kill: B1 FAIL)

| read | S3-Ctrl 2026 / 2027 | S3-Sil 2026 / 2027 | S3-SilP 2026 |
|---|---|---|---|
| TEST_step_all | 0.1921 / 0.2009 | 0.2124 / 0.2026 | 0.1885 |
| TEST_step_op | 0.5234 / 0.5194 | 0.5402 / 0.5234 | 0.5279 |
| TEST_step_ptr | 0.2421 / 0.2509 | 0.2577 / 0.2504 | 0.2371 |
| TEST_ans | 0.0840 / 0.1028 | 0.1028 / 0.0840 | 0.0879 |
| k=0 P(M \| U=1) | 0.4570 / 0.4583 | 0.4782 / 0.4672 | 0.4387 |
| k=0 within-model OR | 3.00 / 3.32 | 3.11 / 4.01 | 2.78 |

- **SIL-B1: FAIL.** ratio(S3-Sil) **1.46** (bar ≥ 1.60) vs 1.33; Δ log +0.096, bootstrap 95% CI **[−0.080, +0.283]** (bar: lower > 0). Prediction PASS: **miss**.
- **SIL-B2: FAIL.** mean P(M | U=1) **+1.5 pts** (bar +4.0); both seeds above the S3-Ctrl mean (the clause holds; the size does not). Prediction lean FAIL: right.
- **SIL-B3: PASS.** step_all +1.1 pts, step_ptr +0.8 pts (bars ≥ −1.0). Prediction PASS: right.
- **SIL-B4: PASS.** S3-Sil 2026 − S3-SilP 2026 = **+3.9 pts** (bar +3.0). Prediction "follows B2": miss (B4 passed alone).
- **§5 oracle read (reported; `docs/artifacts/wave_v3_silhouette_oracle.json`):** gold type as the silhouette: P(M) **+1.1 / +2.1 pts**; on items whose own op was wrong **+3.2 / +5.9 pts**. Prediction ≥ +5 overall: miss. The road IS used (not ≈ 0), weakly.
- **§9.1 conjugacy read (zero-GPU; `docs/artifacts/wave_v3_silhouette_conjugacy.json`): UNINFORMATIVE by the pinned rule.** The free phases moved 0.083–0.101 rad (threshold 0.1) and every statistic tracks its seeded-init value (e.g. 0.061 vs init 0.057; 0.170 vs 0.161). Beside: the switch worked as **fixed random type codes**; the network learned around them. S3-SilT therefore tests conjugate-structured random codes against independent random codes.
- **READ (no claim):** every read points the same way and none clears its bar: the item's own type helps a little (+1 to +1.5 pts), and a wrong item's type (the placebo) **hurts** (below S3-Ctrl on every read). At n = 1,012 these sit at about one SE. The step type, delivered to the pointer query as a label, is a weak shared cause; most of the coupling stays in the items.
- **§6 next form (named, not registered): the silhouette at the reader** -- segment and classify the step span before decoding, so the operand query is built from the classified span rather than from a type label. Must be built MLP-free (§7 disclosure).
- **§9.2 fire rule:** SIL-B3 passed → **S3-SilT fires** (unit `silt`, queued under `.cache/gpu.lock` behind the shtuka arm).

### 8.2 Spark 1 verdict (2026-12-12 11:47; `docs/artifacts/wave_v3_silt_verdict.json`): **T-B1 PASS (EQUIVALENT), T-B2 FAIL**

| read | S3-Sil 2026 / 2027 | S3-SilT 2026 / 2027 |
|---|---|---|
| TEST_step_all | 0.2124 / 0.2026 | 0.1961 / 0.2066 |
| k=0 P(M \| U=1) | 0.4782 / 0.4672 | 0.4456 / 0.4556 |
| k=0 inverse-op (−, ÷) P(M \| U=1) | 0.6432 / 0.6433 (n 185 / 171) | 0.6118 / 0.6077 (n 170 / 181) |

- **T-B1: PASS** (step_all −0.6 pts, P(M | U=1) −2.2 pts; bounds ±1.0 / ±2.5). Prediction PASS: right. The conjugate structure costs nothing measurable with 384 instead of 640 free phases.
- **T-B2: FAIL** (inverse-op −3.4 pts; bar +5.0, and the sign is wrong). Prediction FAIL (underpowered, pinned): right.
- **READ:** tying the inverse ops as conjugates is free but buys nothing; every SilT read sits slightly below S3-Sil, inside the equivalence bounds. With the phases near their random init (§8.1), "conjugate-structured random codes" and "independent random codes" serve the road equally. Spark 1 closes on this chassis; the lock's inverse-op structure would need a road where the phases actually train (a larger learning rate on the phases, or the reader-side form).

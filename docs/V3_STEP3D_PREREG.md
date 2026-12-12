# Wave V3 Step 3D — Answer-Key-Gated Offline Data Expansion (Pre-Registration)

**Pinned:** 2026-12-12, before any Step 3D generation, training, or measurement. **Authors:** Claude (draft) · Bryce (the word) · Gemini (implementation).
**Base:** `S3-Ctrl` recipe (`docs/V3_STEP3_PREREG.md` §4, §5: student word states, `bs 64`, `dropout 0.20`, `wd 1e-2`, final step only).
**Rule:** bars are read at the final step only, on twinned seeds `2026` and `2027`, and they do not bend after the read.

---

## 0. Why this step exists (what Step 3S established)

`S3-Ctrl` on nested natural subsets at a fixed 3,000 steps (`results/wave_v3_step3_scaling.json`):

| natural n | TEST_step_all | TEST_step_op | TEST_step_ptr | TEST_ans |
|---|---:|---:|---:|---:|
| 1,334 | 13.15% | 45.44% | 18.56% | 3.36% |
| 2,668 | 16.36% | 49.45% | 21.32% | 7.41% |
| 5,337 | 19.65% | 52.14% | 24.65% | 9.34% |

- Each doubling of natural data adds about **+3.25 pts of TEST_step_all**, and the two increments match (+3.21, +3.29).
- The epoch-matched control holds: 50% data at 3k steps versus 100% at 6k steps (both 72 epochs) still gives +3.62 pts.
- Training longer alone is flat: going from 3k to 6k steps on 100% adds only +0.33 pts.

**Read honestly, the curve has limits:**
- Not every metric grows at a constant rate per doubling. TEST_ans increments are **+4.05 then +1.93**, and TEST_step_op is +4.01 then +2.69; both are slowing down. Only step_all and step_ptr look constant.
- The slope was measured on **natural GSM8K-train text**. Generated text will transfer at some efficiency `e` below 1. This step measures `e`, and its bars are pinned assuming `e ≈ 0.3`, not `e = 1`.
- The ORIG figures on the 25% and 50% arms are partly held-out reads, because ORIG items are not all inside the nested prefixes. They are not fit numbers.

**Theory line served:** CLAUDE.md §8, Data. GSM8K-style natural-language text, graded on intermediate gold, with "the answer key gates all training data."

---

## 1. The contract: generators emit raw GSM8K format, and the existing machinery does everything else

Each generated item is a GSM8K-shaped record: `question`, and an `answer` whose solution lines carry `<<expr=res>>` calculator annotations and end in `#### final`.
It passes **unchanged** through the same pipeline as the real data:
- tokenization, mining, and binarization in `scripts/gsm_bench_data.py`;
- licensed constants and the 29-constant bank from `gsm8k_counterfactual_v2.licensed`;
- the representability census: KMAX = 10, LQMAX = 240, unsourced, unary, or power operands excluded, last step must equal final;
- the same student-reader state precompute that produced `.cache/gsmb_student_states.npy`.

Generation needs no new miner and no new executor. If an item can't be mined, it is rejected and counted.

### 1.1 Two tiers of generated text

| Tier | Prompt input | What it adds |
|---|---|---|
| **R (re-skin)** | one TRAIN item (question + annotated solution) | A new scenario, new entities, new numbers, new wording, and the **same op skeleton**. It targets the measured wall: choosing the op from unseen wording (oracle-type read: gold type lifts TEST_step_all from 0.12 to 0.42). |
| **N (novel)** | an op skeleton sampled from TRAIN's distribution of op sequences (length 2–8), plus a topic seed from a fixed list | New programs that are not copies of a TRAIN skeleton. Adds program diversity. |

The main dose arms use an R:N mix of **50:50**.

### 1.2 Prompting fences (from the 10-22 ruling)

Generation is offline, done by Claude Code subagents. It is a dataset made in advance, not an API call inside the system.
- **No generator prompt ever contains a GSM8K-TEST item, a TEST-derived item, or a MATH item.**
- Generator code does not import the TEST split.
- TEST is loaded only by the post-hoc disjointness filter (W4 below), which never writes back into prompts.

---

## 2. The gate (custody: generated answers are not gold until witnessed)

An item enters training only if **all five** checks pass. Each accepted item carries a stamp recording which checks it passed, and every rejection is logged with its reason.

| # | Witness | Passes when |
|---|---|---|
| **W1** | Format + miner | Parses as GSM8K. Every `<<expr=res>>` is arithmetically correct (miner check, zero tolerance). The last step equals `#### final`. It passes the representability census. |
| **W2** | Juliet | The mined pointer program, run by `JulietSymbolicExecutor` on the question's own numerals and licensed constants, reproduces `final`. Every step is valid, and `final` is a non-negative number. |
| **W3** | Blind solver | A **separate** agent instance, on a different model from the generator, sees only the question and solves it. Its answer must equal `final`. This catches **underdetermined text** (a question that agrees with its own annotation but doesn't pin it down), the main failure mode of synthetic GSM data. W1 and W2 can't catch it. |
| **W4** | Disjointness | Text is normalized (lower case, numerals → `<num>`). Reject if the item shares any **10-token span** with any GSM8K-TEST question, or has token-set Jaccard **> 0.5** with any TEST question, or matches any TEST item's (op sequence, numeral multiset). Exact duplicates within the generated set and against TRAIN are removed. |
| **W5** | Spot audit | 100 accepted items drawn at random are read for sense (is the problem coherent, and does the annotation match the story). The fault rate is reported. |

**W4 baseline (computed before generation and reported):** the same three statistics for natural TRAIN against TEST. The accepted generated set's flag rate before filtering must not exceed TRAIN's own natural rate by more than 2×. If it does, the generator is drifting toward TEST and that is a finding, even after filtering.

---

## 3. Sequence (hold for the word before each GPU fire; generation itself costs no GPU)

| Step | What | Gate to continue |
|---|---|---|
| **P0 pilot** | Generate 1,000 items (500 R, 500 N). Run W1–W5. Report acceptance per witness, W3 agreement, W5 fault rate, op-sequence and length histograms against TRAIN, the W4 baseline comparison, and **tokens spent per accepted item**. | Overall acceptance **≥ 40%**, W5 fault rate **≤ 5%**, W4 flag rate within 2× of the TRAIN baseline. A miss → fix the generator prompts and re-pilot; no scaling. |
| **Budget pin** | From the P0 cost per accepted item, Bryce picks `G_max ∈ {20k, 40k}` **before any training read.** Doses are then fixed (§4). | — |
| **Generate** | Generate to `G_max` accepted items in rounds. Doses are **nested prefixes** (`G_1 ⊂ G_2 ⊂ G_max`), as in 3S. Mine, then precompute student states (CPU/GPU precompute only). | Census and stamps logged; W4 is re-run on the full set. |
| **TEST-CF build** | Eval-only TEST-derived counterfactuals (§4.3). | — |
| **D runs** | §4 arms. | — |

---

## 4. Arms and bars

### 4.1 Arms (`S3-Ctrl` architecture; uniform sampling over the union; 36 epochs over the union)

The step budget scales with the union so that every item gets the same number of epochs: `steps = ceil(36 · (5,337 + G) / 64)`.

The 3S read supports this choice: 36 epochs was near the TEST peak, more steps alone were flat, and epoch-matched data still added +3.62 pts.

**Dose law declaration:** natural share of the mix is `5,337 / (5,337 + G)`, reps-per-unique = 36 for every item, natural and generated alike.

| Arm | Data | Seeds | Role |
|---|---|---|---|
| **D0** | natural 5,337 (36 ep = 3,000 steps) | 2026, 2027 | anchor (reused from Step 3 / 3S) |
| **D1** | natural + G_1 | 2026, 2027 | dose |
| **D2** | natural + G_2 | 2026, 2027 | dose |
| **D3** | natural + G_max | 2026, 2027, **2028** | top dose; seed 2028 is Panel D's third member |
| **D-R** | natural + G_2 of tier R only | 2026 | attribution (diagnostic, unbarred) |
| **D-N** | natural + G_2 of tier N only | 2026 | attribution (diagnostic, unbarred) |

**Doses:**
- if `G_max = 40k`: `G_1 = 5k`, `G_2 = 15k`, `G_max = 40k`. The union is about 1.9×, 3.8× and 8.5× natural, roughly 0.9, 1.9 and 3.1 doublings.
- if `G_max = 20k`: `G_1 = 5k`, `G_2 = 10k`, `G_max = 20k`. That is roughly 0.9, 1.6 and 2.4 doublings.

### 4.2 Bars (D3 against D0; twinned means unless stated)

The bar values below are for `G_max = 40k`. For 20k, the thresholds in brackets apply.

| Bar | Pass condition |
|---|---|
| **D-B1 transfer** | mean TEST_step_all(D3) − mean(D0) **≥ +3.0 pts** [+2.3], and **both** D3 seeds score above D0's mean |
| **D-B2 answers** | mean TEST_ans(D3) − mean(D0) **≥ +2.5 pts** [+2.0] |
| **D-B3 dose** | mean TEST_step_all strictly increasing across D0 < D1 < D2 < D3 |
| **D-B4 op wall** | mean TEST_step_op(D3) − mean(D0) **≥ +3.0 pts** [+2.3] (the measured wall moves, not only pointers) |
| **D-B5 seed spread** | per-arm \|2026 − 2027\| ≤ 2.5 pts on TEST_step_all (a miss → seed 2029 before any claim) |
| **D-B6 Panel D** | D3 seeds 2026, 2027 and 2028, 3/3 unanimous on TEST: precision **≥ 35%** at coverage **≥ 5.0%** (G6's bar, carried over unbent) |

**Arithmetic behind the bars:**
- With 3.1 doublings at `e = 0.3` and 3.25 pts per natural doubling, the expected D-B1 lift is about **+3.0 pts**.
- The SE of a TEST_step_all read at n = 1,012 and p ≈ 0.2 is about 1.26 pts. The SE of a difference between two twin means is about 1.26 pts as well. So +3.0 pts is about 2.4 SE, and the both-seeds clause guards against a single lucky seed.
- **Honest prior:** `e` is unknown. Gains from synthetic GSM-style data in the literature vary a lot with how faithful the generator is. My expectation is that D-B1 passes narrowly or misses narrowly. D-B6 is the least likely to pass.

### 4.3 Mechanism reads (reported, not barred)

- **Efficiency `e`** for each dose = (TEST_step_all gain over D0) ÷ (3.25 × log₂ of the union over natural). This is the headline number for deciding whether to generate more.
- **Tier attribution:** D-R minus D-N on TEST_step_op and TEST_step_ptr. **Prediction:** R moves step_op more and N moves step_ptr more. That prediction is pinned here; it is not a bar.
- **TCFNAME (TEST-derived name counterfactuals, eval only, never trained on):** first names in TEST questions are swapped using the CFNAME machinery, and the pointers are re-run. Report TCFNAME_ans ÷ TEST_ans for D0 and D3.
  - **TCFNUM (TEST-derived numeral counterfactuals, eval only):** numerals in TEST questions are changed with the CF-v2 machinery and gold is recomputed by re-running the mined TEST program. Report TCFNUM_ans ÷ TEST_ans for D0 and D3. *(Amended 2026-12-12 before any D read: the draft excluded it on the belief that numerals are masked. They are masked only in bench tokens; the student states see raw numerals, so this is a real read.)*
- **Generator-dialect monitor:** accuracy on a held-out 1,000 generated items. Report the gap: generated held-out − TEST.
- ORIG / CFNUM / CFNAME are reported as fit monitors only, with no bars (Step 3's correction: these reward train-graph fit).

### 4.4 Kill and diagnosis rules (read in this order)

1. **A W4 post-hoc failure** in any accepted training item (a TEST overlap found after training) **voids every arm that included it**. Re-filter, then re-run.
2. **D3 − D0 < +1.0 pt on TEST_step_all** → generated text does not transfer (`e ≈ 0`). Stop generating. Autopsy the distribution gap: lexical statistics, op-sequence and length histograms against TEST, and W5 faults. The next form is a generator change, not a bigger dose.
3. **The dialect gap is large** (generated held-out much higher than TEST, and D-B1 fails) → the model learned the generator's dialect. Report it; tier R with more varied wording is the next form.
4. **D-B1 passes but D-B4 fails** → data moved pointers but not op choice. The op wall is then representational (type recognition), which points back to the oracle-type read and the step-type organs.

---

## 5. Disclosures

- Generated text is **not GSM8K text**. Every write-up states that the TEST gain comes from GSM8K-train plus generated, answer-key-gated, TEST-disjoint problems. The headline number is the raw GSM8K figure (× 1,012 / 1,319), with the representable-subset number next to it.
- W3 makes acceptance depend on an LLM solving the problem. That biases the corpus toward problems a model can solve blind, which are likely easier than TEST on average. The difficulty distribution (steps per item) is reported against TEST.
- Wave V3 organs do not enter this step. Step 3 found no measurable organ effect (`S3-A = S3-Ctrl`). Data is tested on the control chassis alone, so the data effect is attributed cleanly. If the organs are to be re-auditioned at scale, that is a separate registration fired only after D3 passes.
- Cost: generation spends LLM tokens for roughly 2 × G_max / acceptance calls, counting generation and blind solving. P0 measures the cost before Bryce pins G_max.

---

## 6. Verdicts

### 6.1 P0 Pilot Verdict (2026-12-12, 1,000 Items, Zero GPU — **3/3 P0 GATES PASS**, Dialect Fix Flagged Before Scaling)

- **Models Pinned for Pilot:** `pro` generator (20 strictly `TEST`-fenced shards of 50 items: `500` Tier-R + `500` Tier-N) + `flash` independent blind solver (`W3`, strictly separate model reading question-text only). Commit `799e86aa` (`results/wave_v3_step3d_p0_census.json`).
- **W4 Natural `TRAIN`-vs-`TEST` Baseline (`n = 5,337` vs `1,319` raw / `1,012` mined `TEST`):** `111 / 5,337` flagged (**`2.08%`**; `21` `span10`, `57` `jaccard`, `33` `sig`) → **`2×` cap = `4.16%`**.
- **P0 Witness Cascade (`1,000` generated items):**
  - **W1 + W2 (unchanged `gsm_bench_data.program()` + `JulietSymbolicExecutor`, `final ≥ 0`):** **`1,000 / 1,000` (`100.0%`)** (`500` R, `500` N).
  - **W3 (`flash` blind solver, question-only):** **`1,000 / 1,000` (`100.0%`)** exact agreement.
  - **W4 (post-hoc TEST disjointness):** **`999 / 1,000`** accepted (`1` `w4:sig` filtered; `0` `span10`, `0` `jaccard`, `0` `dup_train`, `0` `dup_gen`) → pre-filter flag rate **`0.10%`** (`20×` below natural `TRAIN`, **PASS ≤ `4.16%`**).
  - **Overall Acceptance:** **`99.9%` (`999 / 1,000`: `499` R + `500` N)** → **PASS (`≥ 40%`)**.
  - **W5 (100-item independent spot audit of `.cache/step3d_p0/w5_spot_audit_100.md`):** **`0 / 100` (`0.0%`) hard faults**, **`4 / 100` (`4.0%`) strict borderline coherence/scope faults** (`P0_N_0430`, `P0_R_0210`, `P0_R_0225`, `P0_N_0205`) → **PASS (`≤ 5%`)** under both hard and strict counting.
- **Distribution Match vs. Real `GSM8K_TEST` (`n = 1,012`):**
  - Mean length: `P0 = 54.7` tokens vs. `TRAIN = 51.0`, `TEST = 51.4`.
  - Op share (`+ / - / * / /`): `P0 = 27.0% / 16.4% / 37.8% / 18.8%` vs. `TEST = 27.6% / 16.7% / 38.2% / 17.6%` (within `~1 pt` on all 4 ops; step lengths span `2..10`).
- **Honest Dialect / "LLM-ese" Audit Warning (Fix Before Full Scaling!):**
  - Lexical audit + W5 caught a real **generator-dialect risk** driven by our 30 small-business `NOVEL_TOPICS` seeds: unique vocab is `3,705` vs `4,323` in `GSM8K_TEST` (`85.7%`), ~95% of W5 items sit in 13–14 small-town shop domains (missing household/family, sibling ages/heights, shopping/allowances/tips/taxes, recipes/homework/grades, speed/distance, perimeter/area), compound nature-word shop names (`Pinecrest`, `Oakridge`, `Sunridge`) and a narrow 33-person name pool recurred (including 1 near-clone gift-card pair at `n=100`), ~47% opened S1 with a fronted scene-setting comma clause rather than GSM8K's direct `Subject + Verb`, and `"how many"` outweighed `"how much"` (`557` vs `327` in TEST).
  - **Required pre-scaling prompt fix (zero re-architecture):** expand `NOVEL_TOPICS` from 30 → 150+ GSM8K-matched everyday domains, inject random person names from the full names corpus (banning compound nature-word business names), target ≥70% direct `Subject + Verb` S1 openings, and balance `"how much"` vs `"how many"` before generating to `G_max`.
- **Cost & Throughput Estimate (for Bryce's `G_max ∈ {20k, 40k}` Budget Pin):**
  - Payload I/O measured: `~327` tokens / accepted item (`~800–1,000` total tokens / accepted item including system prompt + blind-solver CoT).
  - Wall-clock observed: `~24 min` for `1,000` accepted items across 6 parallel subagent workers (`pro` gen + `flash` blind solve) → `20k` ≈ `~16–20M` tokens (`~8h` at 6 workers / `~4h` at 12 workers); `40k` ≈ `~32–40M` tokens (`~16h` at 6 workers / `~8h` at 12 workers).
  - **Also note (student-state precompute audit):** `.cache/distill_reader_nmdb768x8_s30000.safetensors` + `scripts/distill_reader.py` are verified on disk for precomputing exact `2048`-dim student states on generated items; and `.cache/gsmb_student_states.npy` encodes raw numerals (`max_abs_diff(ORIG, CFNUM) = 1.084`).

### 6.2 Claude audit of P0 (2026-12-12; conditions on scaling, before any D read)

1. **The gate has not yet been shown to fire.** W1–W3 rejected 0 of 1,000. Before scaling, run a **positive control**: 50 deliberately broken items (10 wrong annotations, 10 wrong `####`, 15 underdetermined questions with a missing quantity, 15 ambiguous "how many/how much" referents) planted in an unlabeled batch. W3 must reject **≥ 80%** of the underdetermined/ambiguous plants and W1/W2 **100%** of the arithmetic plants. A gate that never fires is untested, not clean.
2. **Tune the generator to TRAIN statistics, never TEST.** The dialect fix's targets (vocabulary, domain mix, S1 openings, how many/how much balance) are computed from **GSM8K-train** only. Fitting the generator to TEST's marginal statistics is a mild form of training on TEST. P0's TEST-side distribution numbers stay as a reported diagnostic.
3. **Re-pilot after the fix.** The P0 gates were passed by the *old* prompts. A 300-item re-pilot of the fixed generator must clear the same three gates plus the positive control before generation to `G_max`.
4. **W3 independence is partial.** The generator (pro) and blind solver (flash) are one model family, so their errors are correlated. Disclose it. If a different-family solver is available offline, use it on a 500-item sample and report agreement.
5. **Precompute contract.** Generated items get student states from the same reader checkpoint on **raw text with numerals visible**, with the same word alignment and the same assert-on-word-sequence as the banked states.

### 6.3 P0.2 Re-Pilot, 50-Plant Positive Control, & 8-Cell `(U, M, S)` Verdict (2026-12-12, Zero GPU — **ALL §6.2 CONDITIONS PASS**, `G_max = 20k` Pinned)

- **Budget Pin (§3):** **`G_max = 20k`** pinned before any training read (doses `G_1 = 5k`, `G_2 = 10k`, `G_max = 20k`; 2.4 doublings; `D-B1 ≥ +2.3 pts`, `D-B2 ≥ +2.0 pts`, `D-B4 ≥ +2.3 pts`).
- **8-Cell `(U, M, S)` Hexagonal Diagnostic on Saved Step 3 Checkpoints (`n = 3,978` `TEST` steps, zero GPU):**
  - Across all steps (`S3_Ctrl` `2026 / 2027`): `P(U) = 52.3% / 51.9%`, `P(M) = 24.2% / 25.1%`, `P(U & M)_obs = 19.2% / 20.1%` vs. independence `12.7% / 13.0%` (`OR = 4.94× / 5.43×`).
  - Conditioned strictly on **emitted steps** (`k < len(p_prog)`, excluding premature `STOP`): `P(M | U=1) = 36.7% / 38.7%` vs. `P(M | U=0) = 13.3% / 13.3%`, **odds ratio = `3.79× / 4.12×`**, `P(U & M) = 21.3% / 22.4%` vs. independence `15.6% / 16.2%`.
  - Hexagonal failure mass (`S3_Ctrl 2026`): `U1M1S1` (all 3 right) = `19.2%`, `U1M0S1` (pure pointer miss given op) = **`33.1%`**, `U0M0S1` (entangled op+pointer miss) = **`32.6%`**, `U0M1S1` = `5.0%`, `U0M0S0` (early STOP) = `10.1%`, `Solve` valid on emitted steps = **`99.92%`**. Conclusion: `U` and `M` are strongly coupled (`~4×` OR) *and* half of `U=1` steps still miss pointers (`U1M0S1`), confirming both Tier-R and Tier-N targets.
- **Condition 1 — 50 Planted Positive-Control Gate Test (`results/wave_v3_step3d_p0v2_repilot.json`, unlabeled & shuffled under `BLIND_XXXX` IDs):**
  - `wrong_annot` caught by `W1`: **`10 / 10` (`100.0%`)** (`w1:self_inconsistent`)
  - `wrong_final` caught by `W1`: **`10 / 10` (`100.0%`)** (`w1:final_not_in_trace`)
  - `underdetermined` rejected by blinded `W3` (`flash`): **`15 / 15` (`100.0%`)** (`w3:blind_no_answer`)
  - `ambig_referent` rejected by blinded `W3` (`flash`): **`15 / 15` (`100.0%`)** (`w3:blind_no_answer`)
  - **Total escaped plants:** **`0 / 50`** → **PASS** (`100%` arithmetic bar + `100% ≥ 80%` W3 bar).
- **Conditions 2 & 3 — 300-Item TRAIN-Calibrated Re-Pilot (`150` R + `150` N, zero `TEST` inspection):**
  - Acceptance: **`99.67%` (`299 / 300`: `150` R + `149` N)** → **PASS (`≥ 40%`)** (`1` real Tier-N caught by `W3`).
  - `W4` TEST Disjointness: **`0.00%` (`0 / 299` flagged)** vs. `2.08%` natural `TRAIN` (`2×` cap `4.16%`) → **PASS**.
  - `W5` Independent 100-Item Spot Audit (`.cache/step3d_p0_v2/w5_spot_audit_100.md`): **`0 / 100` (`0.0%`) hard faults**, **`4 / 100` (`4.0%`) strict borderline** (all 4 Tier-N: `P0V2_N_0140`, `P0V2_N_0118`, `P0V2_N_0142`, `P0V2_N_0015`) → **PASS (`≤ 5%`)**.
  - Dialect vs. `GSM8K-TRAIN`: small-town shop monoculture `~90% → ~8%`, banned compound nature-word shop names `0 / 100`, manual S1 direct `Subject + Verb` `84%` (vs `81.8%` `TRAIN`), mean words `45.7` (vs `46.2` `TRAIN`), matched-`n` unique vocab `1,052` (vs `1,044` `TRAIN`), `$` share `30.1%` (vs `29.6%` `TRAIN`), `"how many"` `55.2%` (vs `55.2%` `TRAIN`). Three minor remaining tells flagged by W5 (`22%` `"Name1 and Name2"` S1 tic, `16%` `"How many dollars"`, 150-topic saturation at 20k) patched in `step3d_gate.py` (`75%` 1-name bias + `50%` open broad-category hints) prior to `20k` scaling.
- **Condition 4 — W3 Model-Family Disclosure:** `pro` (generator) and `flash` (blind solver) belong to the same Gemini model family, so correlated blind spots remain possible and are explicitly disclosed here.

### 6.4 Claude audit of §6.3 (2026-12-12)

- **Controls and re-pilot: accepted.** 50/50 plants caught by a gate that now demonstrably fires; the dialect is calibrated to TRAIN only. `G_max = 20k` stands.
- **The 8-cell (U, M, S) read has no artifact.** No script or JSON in `scripts/` or `results/` carries the odds ratios or cell masses (conviction index: numbers quote artifacts or get struck). Commit the script and `results/wave_v3_umsx_cells.json` before the read is cited again.
- **S is almost always 1** (valid execution 99.9%), so the hexagon reduces to a 2×2 in U × M. "Solve" here is the exact executor, which is right by construction; it is not a measured skill.
- **The coupling may be an alignment artifact.** Steps are scored by position k against gold. Once a model skips, inserts or reorders a step, every later step fails op AND pointer together, which inflates P(U & M) with no shared cause. Re-read on **k = 0 only** (first step, no cascade possible) and on aligned steps (match by gold op/operand set, not by index). If the OR stays ≈ 4 at k = 0, the coupling is real.
- **The largest single failure cell is U1M0S1 (33%: op right, pointers wrong).** Binding is the bigger wall in mass. The read does not "validate" the 50:50 R:N split (that was pinned before the read); it is consistent with it.

### 6.5 Cascade-Free Shtuka-Leg (`U × M`) Artifact & Re-Read (2026-12-12, Zero GPU)

- **Committed Artifacts:** Reproducible script `scripts/eval_wave_v3_step3_ums_8cell.py` + JSON artifacts at `docs/artifacts/wave_v3_umsx_cells.json` (git-tracked) and `results/wave_v3_umsx_cells.json` (local).
- **Reduction to `2×2` (`U × M`):** Valid execution on emitted steps is `99.78–99.86%` across all 4 state arms (`S` is correct by construction via `JulietSymbolicExecutor`), reducing the 8-cell table cleanly to `U × M`.
- **Decisive Cascade-Free Re-Read (`S3_Ctrl` `2026 / 2027` and `S3_A` `2026 / 2027`, `TEST` `n = 1,012`):**

| View (`S3_Ctrl 2026 / 2027` — `S3_A 2026 / 2027`) | `n` | `P(M \| U=1)` | `P(M \| U=0)` | **Odds Ratio (`95% CI`)** | `χ² (1 df)` |
|---|---:|---:|---:|---:|---:|
| `emitted_positional` *(original, allows cascade)* | `3,581 / 3,565` | `36.7% / 38.7%` | `13.3% / 13.3%` | `3.79 / 4.12` *(S3-A: `3.16 / 3.52`)* | `243 / 278` |
| **`k = 0` only, all items** *(ZERO cascade)* | `1,012` | **`45.7% / 45.8%`** | **`21.9% / 20.3%`** | **`3.00 [2.23, 4.05]` / `3.32 [2.45, 4.51]`** *(S3-A: `2.89 / 3.19`)* | **`54.3 / 63.0`** |
| **`k = 0` single-leaf only** *(ZERO cascade + ZERO branch ambiguity)* | `531` | **`49.9% / 49.6%`** | **`24.2% / 23.3%`** | **`3.12 [2.10, 4.63]` / `3.24 [2.16, 4.86]`** *(S3-A: `2.82 / 3.10`)* | **`32.9 / 33.6`** |
| **`k = 0` leaf-aligned (ptr-first)** *(strictest anti-bias control)* | `1,012` | **`46.8% / 46.1%`** | **`31.4% / 29.6%`** | **`1.92 [1.43, 2.57]` / `2.04 [1.51, 2.74]`** *(S3-A: `1.76 / 2.03`)* | **`19.5 / 22.6`** |
| **`prefix_exact_aligned`** *(all prior steps `0..k-1` exact)* | `1,447 / 1,462` | **`49.8% / 52.4%`** | **`21.7% / 19.2%`** | **`3.59 [2.77, 4.64]` / `4.65 [3.56, 6.07]`** *(S3-A: `3.19 / 3.81`)* | **`100.4 / 138.9`** |

- **Verdict on the Shtuka / Dancer Coupling Prediction:** **CONFIRMED (real coupling, partially inflated by cascade).** Roughly 20–30% of the naive positional OR (`3.8–4.1× → 3.0–3.3×`) came from downstream cascade/shift; the remaining **`OR = 3.1–3.2×` (`χ² ≈ 33, p < 10⁻⁸`) on single-leaf `k = 0` steps** (and `OR = 1.9–2.0×`, `p < 10⁻⁵` even under pointer-first leaf alignment) is genuine `U × M` coupling. Simultaneously, `P(M | U=1) ≈ 50%` at `k = 0` confirms Claude's point that `U1M0` (op right, pointers wrong) remains the largest single failure cell by volume.

### 6.6 Claude cross-seed control on the k = 0 U × M coupling (2026-12-12, zero GPU; `scripts/eval_wave_v3_step3_ums_xseed.py`)

Shared item difficulty also couples two legs: hard sentences are hard on both. Control: take U from one model and M from an **independently trained** model, on the same k = 0 steps (n = 1,012).

| U from | M from | OR [95% CI] |
|---|---|---|
| Ctrl 2026 | Ctrl 2026 (within) | 3.00 [2.23, 4.05] |
| Ctrl 2027 | Ctrl 2027 (within) | 3.32 [2.45, 4.51] |
| A 2026 | A 2026 (within) | 2.89 [2.15, 3.90] |
| Ctrl 2026 | Ctrl 2027 (cross) | 2.43 [1.82, 3.25] |
| Ctrl 2027 | Ctrl 2026 (cross) | 2.33 [1.74, 3.10] |
| A 2026 | Ctrl 2027 (cross) | 2.36 [1.77, 3.14] |
| Ctrl 2026 | A 2027 (cross) | 2.20 [1.66, 2.93] |

Per-leg reproducibility across seeds is high (U OR 25.5, M OR 12.4), so cross-model attenuation from seed noise is small.

**Read:** the coupling is real, and **most of it (about three-quarters, on the log-odds scale) lives in the items**: texts whose operation is recognizable are texts whose operands are recognizable, for any model trained on this data. The residual within-model coupling is about 1.3× (3.15 / 2.35), and its CIs overlap the cross-model ones, so it is **not demonstrated** at n = 1,012. The shtuka-leg reading is supported as a property of the problem text, not (yet) as a shared cause inside the model.

*(D0–D3 training verdicts appended after Bryce's "go" on `20k` vs. `5k` generation, `TCFNAME`/`TCFNUM` build, student-state precompute, and GPU fire word; §0–§5 untouched)*

## 7. Registration added 2026-12-12 (before any D read): the coupling ride-along and the silhouette pointer

**7.1 Ride-along mechanism read (reported, not barred; zero extra GPU).** On every twinned D arm, report the k = 0 within/cross U × M ratio (`scripts/eval_wave_v3_ums_coupling_baseline.py` method: paired item bootstrap, 2,000 draws, seed 20261212) and P(M | U=1). The comparator is D0 = S3-Ctrl: ratio **1.33 [1.15, 1.54]**, P(M | U=1) **0.457 / 0.458**. **Prediction:** data raises both legs and the item-owned coupling, but **not** the model-owned ratio: D3's ratio stays inside [1.15, 1.54]. Data teaches the shadows; it does not build the shared cause.

**7.2 Correction to §6.6 (Claude).** "Not demonstrated at n = 1,012" compared overlapping per-pair CIs, which is not a paired test. Paired and pooled, the model-owned coupling is 1.30 [1.17, 1.44] (S3-Ctrl alone 1.33 [1.15, 1.54]). It is real and small; the items own about three quarters of the coupling on the log scale. The §6.6 table and the rest of its read stand.

**7.3 The silhouette road** is registered separately in `docs/V3_SILHOUETTE_PREREG.md` (natural data only, so §5's fence holds: no organ enters a D arm).

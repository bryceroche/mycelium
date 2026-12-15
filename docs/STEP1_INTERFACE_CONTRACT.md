# The Step-1 -> Step-2 interface contract (v1 pinned 2026-12-15)

Step 1 reads English and emits a typed factor graph. Step 2 (NOBIAS + the exact executor / CSP certifier) solves it. This page fixes
what crosses that doorway. **The machine is `mycelium/step1_contract.py`** (`validate`, `normalize`, `split`). This page explains it;
when the two disagree, the code is right and this page gets fixed.

Theory lines:
- the two jaws (neural proposes, symbolic disposes);
- the raw-text fence (the engine consumes parser output, never raw text);
- the bridge rule (only a proof crosses hard);
- the alternation ruling (certificates go back, never raw values).

## 1. The graph (v1)
- `n_vars` ≤ 24, `query`, and `factors` ≤ 24 after expansion. Each factor is one of:
  - `given {var, value}`: value is an exact rational.
  - `rel {op ∈ add | sub | mul, args (repeats allowed), result}`. sub means args[0] − Σ args[1:] = result.
  - Annotation vocabulary, normalized before anything downstream sees it:
    - `macro` (the registry, `mycelium/macros.py`; OP_APPLY, CHAIN_MUL; FRAC_OF = (a·x) // k carries an fdiv);
    - `pct` (a·100 = p·b, rewritten to mul(given p/100, b) = a).
- Precondition: forced propagation (one unknown per factor) reaches the query. That is the regime NOBIAS was trained in.
- Optional fields, **certifier-only**: per-factor `conf` (emitter confidence), `spans` (text provenance), `unit` (exponent vector),
  and a graph-level `restate` list `[var, value]` (values the text states twice).
- `split(g)` returns two things:
  - the NOBIAS item: facs, query, der, ok; exactly the rel-DSL row form, given values never read by the network;
  - the certifier bundle: given values, restatements, units, confidences.
  NOBIAS never sees a value, a unit or a confidence.
- **Why redundancy is certifier-side:**
  - NOBIAS has only seen just-determined graphs. A restated value would appear as a given on a derivable var, which is out of
    distribution.
  - The executor checks a restatement against the derived value for free; a check is a proof, so it may cross hard.

## 2. v2 (pending, needs a NOBIAS form and the word for GPU)
Forward-only factors `fdiv {var, k, result}`, `mod {var, k, result}`, `sel {smaller | larger | even | odd, args, result}`.
- They fire result-from-inputs only; the inputs can't be recovered from the result.
- `validate` accepts them; `split` refuses them (V2_PENDING), because NOBIAS's op embedding has no such op and was never trained on
  a factor that fires in one direction only.

## 3. Coverage of the banked annotated corpus (`scripts/audit_step1_contract.py`; .cache/form_mix_pm35c.jsonl, 50,653 rows)

| class (on primitives, after the registry expansion) | rows | enter the fixture | no key |
|---|---|---|---|
| NATIVE (given + add/sub/mul) | 37,750 | 22,995 (23,000 before the zeroed-vector fence; banked census exact) | nogold 12,759 (1,042 zeroed) |
| MACRO-NATIVE (OP_APPLY / CHAIN_MUL, expanded) | 759 | 354 | 400 zeroed solution, 5 nogold |
| REWRITE (pct) | 26 | 23 | 0 |
| FORWARD (any fdiv / mod / sel, FRAC_OF included) | 12,118 | 4,793 | 5,114 zeroed solution, 515 nogold |

- **v1 covers 23,372 rows (46.1%). Adding v2 brings it to 28,165 (55.6%).** (Fence on; 23,377 / 28,170 before it.)
- Forward rows are not shallow: 731 of their 4,793 fixture rows sit at depth 5+.
- Rewrite exactness, checked on non-degenerate solution vectors: 6,959 / 6,959.
- `scripts/audit_step1_contract_witness.py` passes:
  - every one of the 23,000 banked fixture rows validates, and `split` reproduces its facs / der / ok exactly;
  - 9,595 forward rows validate and are refused as V2_PENDING; 4 exceed 24.

## 4. Custody notes found on the way
- **Zeroed placeholder vectors:** 6,556 mint-looking rows (no `gen`) carry an all-zero `solution` vector. `custody_gold.row_gold`
  reads them as mint rows with gold 0.
- **What the census did:** it dropped most of them as off_key. 5 entered the rel-DSL fixture (their graphs propagate to 0); 1 of the
  47 TRAIN items and 1 of the 3,052 MID items carry such a key.
- **Banked verdicts stand:**
  - training targets are the plan sets, not the key;
  - MID moves by at most 1 / 3052;
  - the fixture is not edited.
- **The fence is built** (2026-12-15, Bryce's word): `row_gold` refuses a mint row whose solution vector is all zeros.
- **Effect on the census:** NATIVE off_key goes 1,029 -> 0. Every off_key row in the banked census was a placeholder, so no real key
  ever disagreed with forced propagation on a native graph. FIXTURE drops 23,000 -> 22,995.
- **FRAC_OF is floor division** (`macros.py`: r = (a·x) // k). Reading it as exact a/k·x would silently mislabel 3,797 factors.

## 5. Redundancy and localization requirements (measured on gold rel-DSL graphs; the three verdicts of 12-14/15)
- **One channel leaves about 1/3 of harmful corruptions silent.**
- **Each independent channel multiplies silence by about 0.6-0.7.**
  - CK + UNIT: 0.200 rewire / 0.244 op-swap.
  - CK2 + UNIT: 0.148 / 0.170.
- **Which channel catches what:** units catch op swaps and name the culprit (unique when they fire); restated values catch rewires but
  smear (about 2.7 suspects).
- **Requirements for an emitter:**
  - emit `unit` where the text gives one;
  - emit `restate` where the text restates;
  - emit per-factor `conf`.
- **Conflicts:** the certifier ranks suspects by `conf` (unmeasured until Step 1 exists) and retracts with justifications (exact,
  keeps ~70%).
- **The main wall is unanimity of independent parse views.** Redundancy is the second wall.

## 6. What this contract does not decide
- How Step 1 is built (the pure-wave intake vs a small encoder first).
- Streaming (partial graphs mid-breath are a distribution shift for NOBIAS and need their own pinned form).
- v2's NOBIAS form.

## 7. The front end: what the rulings allow (2026-12-15)
- **The encoder choice is settled by a ruling, not by preference.** The bookend ruling (canonical BT doc §12, Bryce 12-12) says no
  conventional reader in the canonical machine, "not even as a front end". So a frozen encoder, even the 8M MLP-free RoPE-free
  student reader (dot-product attention), cannot be built forward.
- **It may run only as a MEASUREMENT CONTROL** (the NO-MLP ruling's exception): it bounds the task, is never promoted, and is never
  wired into the canonical pipeline.
- **The canonical path is the Rainbow Prism front bookend, MLP-free, from day one.**
- **Rung-1 English fixture:** the synthetic-English sets barely fit v1.
  - algebra_nl_bigtest is 0 / 1,500 valid: every item is a paired linear system that forced propagation cannot reach (a solver
    search job, outside NOBIAS's precondition).
  - algebra2/3/4 test sets are 0-6% valid, mostly forward ops (v2).
  - The rel-DSL fixture already contains 10,724 GSM8K rows (3,364 problems; dataset answer keys = lawful custody). Their English text
    paired with their contract graphs is the natural rung-1 fixture: prose in, the same graph out, NOBIAS + certifier behind it.
- **Open, Bryce's call:** §12 also says "the wave engine reads TYPED STRUCTURE only, never raw tokens". The prism has to start from
  something.
  - Token-level typed symbols (numeral / word ids as structure) would satisfy the letter of the ruling.
  - Whether that is its intent is a design decision, not an engineering one.

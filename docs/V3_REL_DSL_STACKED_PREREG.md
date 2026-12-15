# Stacked redundancy channels on gold rel-DSL graphs (zero-GPU) -- PREREG

Pinned 2026-12-15, before any read of the new arms. It follows docs/V3_REL_DSL_REDUNDANCY_PREREG.md and
docs/V3_REL_DSL_WEAVE_PREREG.md. Those found that one channel leaves about 1/3 of harmful corruptions silent (DEEP: REWIRE 0.278 CK /
0.325 UNIT; OP 0.573 / 0.377), and that a checksum conflict leaves about 3.7 consistent single-factor suspects (unique 0.143).
Theory line: the bridge rule (only a proof crosses hard), here as how much redundancy the Step-1 doorway needs before the solver's
proofs can both fire and point.

## Feasibility (structure only, read before this pin)
- Every MID and DEEP item has ≥ 2 non-query derived vars (mean 5.96 / 8.85), so a second checksum always exists.
- **Witness, read before this pin:** `WITNESS_ONLY=1 scripts/audit_rel_dsl_stacked.py` reproduces the banked CK and UNIT tables
  exactly (REWIRE and OP, MID and DEEP).
- **By construction:** generic units are a LOCAL check. Every gold factor balances, so when the corrupted factor is unbalanced it is
  the only unbalanced factor. Any conflict that units catch therefore has exactly one suspect.
- **Consequence:** SC-3 below mostly measures how often units fire. It is stated so it can't be read as more than that.
- **Independence arithmetic (from banked numbers):** if CK and UNIT missed independently, CK+UNIT silent would be about
  0.278 × 0.325 / 0.462 = 0.196 (REWIRE) and 0.573 × 0.377 / 1.000 = 0.216 (OP).

## The read (`scripts/audit_rel_dsl_stacked.py`; symbolic; MID 3052 + DEEP 988; REWIRE and OP, the banked draws)
Arms: CK, UNIT (banked), CK2 (two checksums), CK+UNIT, CK2+UNIT. The second checksum var comes from a separate rng stream
(20261215 + 7919·j + split offset), so every banked draw is untouched. SUSPECTS per WIPEOUT: the rel factors whose removal leaves the
graph consistent under the arm (no violation with the arm's givens; with units, every remaining factor balanced).
- **SW (VOID if broken):**
  - the banked-arm reproduction above;
  - W3: the corrupted factor is always a suspect (0 misses).
- **SC-1 STACKING MAKES IT LOUD:** DEEP CK+UNIT SILENT / harmful <= 0.20, for both REWIRE and OP. Prediction 45% (independence puts OP
  at 0.216).
- **SC-2 DIVERSITY BEATS QUANTITY:** DEEP CK+UNIT silent <= CK2 silent - 0.05, for both REWIRE and OP. Prediction 45%.
- **SC-3 STACKING NAMES THE CULPRIT:** DEEP CK+UNIT unique-suspect share of conflicts >= 0.50. Prediction 75%. This is near-structural
  (see the by-construction note above); the informative number is the CK2 unique share (SC-4).
- **SC-4 (descriptive):**
  - CK2+UNIT silent;
  - mean suspects per arm;
  - observed / independence ratio for CK+UNIT;
  - CK2 unique share (do two checksums triangulate?);
  - CK unique share with all-factor candidates, against the banked core-only RT-2 0.143 (a different candidate set, so not a
    witness).

**Scope:**
- Gold graphs of one synthetic rung.
- Units are generic and GENEROUS: a random member of all consistent unit systems, in Z^3. Real text has coarser units, and many
  quantities are dimensionless, so the UNIT numbers are a ceiling.
- Ranking suspects by the BT's own confidence needs a parser's per-factor confidence. That is Step 1, not testable on gold graphs.

## Verdict (2026-12-15, @ 658fd3d8; log logs/stacked.log, docs/artifacts/rel_dsl_stacked.json)
BARS: SW PASS · SC-1 FAIL (OP side) · SC-2 FAIL (REWIRE side) · SC-3 PASS as pinned (pooled), REWIRE alone below.
- **SW:** banked CK / UNIT tables reproduce exactly. W3: 0 misses in 23,607 conflicts. The CK arm's pooled unique share is 0.1432,
  identical to the banked RT-2, so the two candidate sets agree.
- **DEEP SILENT / harmful (MID in brackets):**

  | arm | REWIRE | OP |
  |---|---|---|
  | CK | 0.278 (0.293) | 0.573 (0.566) |
  | UNIT | 0.325 (0.274) | 0.377 (0.334) |
  | CK2 | 0.207 (0.201) | 0.379 (0.378) |
  | CK+UNIT | **0.200** (0.179) | **0.244** (0.200) |
  | CK2+UNIT | 0.148 (0.127) | 0.170 (0.149) |

- **SC-1 FAIL:** REWIRE 0.1998 <= 0.20 passes. OP 0.2435 > 0.20 fails.
- **SC-2 FAIL:**
  - OP: diversity wins big (0.244 vs CK2 0.379, a margin of 0.135).
  - REWIRE: units add no more than a second checksum (0.200 vs 0.207; the bar needed a margin of 0.05).
  - Units are the op-swap channel; checksums are the rewire channel.
- **SC-3 PASS (pooled, as pinned):** the CK+UNIT unique-suspect share is 0.641 (REWIRE 0.454, OP 0.816). Mean suspects: 2.72 REWIRE,
  1.60 OP. REWIRE alone is under 0.50: a rewire that still balances is localized only by the checksum, which smears.
- **SC-4 (descriptive):**
  - Observed / independence for CK+UNIT: REWIRE 1.02, OP 1.13. The two channels miss almost independently.
  - CK2 unique: 0.289 pooled (vs CK 0.143). Two checksums triangulate, about doubling sharp diagnoses, but stay far below units.
  - CK2+UNIT: silent 0.148 / 0.170; unique 0.646 pooled.
- **Reading:**
  - Each independent channel multiplies the silent share by about 0.6-0.7. With three channels (2 checksums + generous units), about
    1/6 of harmful corruptions are still silent.
  - Checksums only see factors upstream of the restated var. A wrong factor downstream of every checksum, near the query, is
    invisible to them. That is the structural floor of value checks; unit checks are local and have no such floor, but they are
    blind to rewires that still balance.
  - Step-1 interface requirement:
    - carry BOTH kinds (units for op swaps, value restatements for rewires);
    - add per-factor parse confidence to rank the REWIRE suspects;
    - measure on real text, where units are coarser than this ceiling.
  - Redundancy alone will not make the doorway airtight. Unanimity of independent parse views (the TTA vote / panel, which already
    certifies at 1.0000 on its tier) remains the main defence, with the solver's proofs as a second wall.

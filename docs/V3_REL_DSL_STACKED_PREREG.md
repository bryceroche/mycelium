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

# Prism Form 0e — the reader on top of the Tree cache (pinned 12-15, before any Form 0e run)

**Bryce's gut (12-15): "caching."** NB-LOCAL is a cache: counted word -> role statistics, looked up. The census showed the reader
and the cache fail on different mentions. A zero-GPU static product (scripts/audit_prism_cache.py, untuned) reaches 0.431-0.444 round 1
against the cache's 0.437. On rare classes it beats both halves (0.23-0.25 vs NB 0.187 / reader 0.21-0.24); on class 51 it drags the
cache down (0.74-0.79 vs 0.868). A static product cannot place the reader on top of the cache. Training the reader on top of it can.

**Theory line served:** "overfit the facts to the Tree, generalize the reader"; storage separate from reasoning. The cache is the Tree
as a literal lookup: counted, never learned. The reader learns the residual.

## The cache (scripts/build_prism_cache.py)
- NB-LOCAL's round-2 statistics: the same features (window words, q flag, decade, exact value), Laplace 1, floor -30.
- **Test mentions:** counts over all train problems (no leak: test problems are not counted).
- **Train mentions:** LEAVE-ONE-PROBLEM-OUT counts, so the cache never sees its own answer and the reader cannot learn to defer to
  a memorized cache. Caveat: near-duplicate problems across train would still leak in training dynamics only; test reads are
  clean regardless.
- **Witness: PASS** (docs/artifacts/prism_f0e_cache_witness.json). LOO vs from-scratch NB without the problem: 9.5e-7. Test cache vs
  NB-LOCAL: 9.5e-7.
- Cache-only: round 2 0.3047 (= NB); round 1 by subtree sum 0.4089 (NB's direct round-1 classifier: 0.4374, the anchor).

## Arms (scripts/run_prism_f0e.py; base = the Form 0c PRIORDROP reader with the fixed prior replaced by the cache)
- **CACHE:** logits = frozen-code reader + cache. ADD encoder, 40% word dropout, one breath.
- **DLIN (measurement control):** linear readout + cache.
- Seeds 0 and 1: 4 runs. LR 1e-2, EMA 0.999 scored, the H3 plateau rule (cap 20000).
- **Witness (CPU): PASS.** eval == forward (0.0), no parameter missing a gradient, the cache enters the logits exactly (6e-8).

## Bars (test, round 1; the number law)
- **F0e-BEAT (the question):** CACHE >= 0.4574 (NB anchor 0.4374 + 0.020) on both seeds. The reader must earn its seat above the
  cache. Prediction 30%.
- Descriptive:
  - CACHE minus the cache alone (0.4089, same metric).
  - Class 51 and rare-class accuracy vs the cache.
  - The reader part alone (logits minus cache, from the saved logits).
  - DLIN minus CACHE.

## What follows
- **BEAT PASS:** the reader-on-cache is Form 0's reader. Organs go back one at a time over it (pairs / M family first), each with
  its own bar, and the cache moves into the Tree (tree_db) as its first real resident.
- **BEAT FAIL:** at one breath, the reader adds less than 0.020 over the cache. The cache stays as the floor, and the next forms
  test whether the organs (pairs, Juliet, breaths) add over the cache, which is where the alternation's value would show.

## VERDICT (12-15): F0e-BEAT FAIL (decided by CACHE seed 0; the remaining three runs were stopped: no result could change it)

| quantity (test, round 1, seed 0) | value |
|---|---|
| cache alone (same metric) | 0.409 |
| **reader + cache, trained (CACHE)** | **0.329** (bar 0.4574) |
| reader part alone (logits - cache) | 0.009 |
| per-mention logit spread: reader part / cache | 6.27 / 5.15 |
| train EMA loss | 0.613 |

- **Reading: a stacking overfit.** The reader learned only as a corrector of the cache (alone it reads nothing). Its corrections, fit on train
  problems where its word phases have memorized the answers, override the cache on test (they are larger than the cache's own spread).
  The leave-one-problem-out cache was honest on train; the reader was not. The trained combination is worse than the cache alone.
- The proper stack cross-fits BOTH experts. The static product with an independently trained reader (audit_prism_cache) reached at most
  +0.007 over the cache. Either way, **at one breath the canonical reader carries little beyond the cached word statistics.**
- **The Form 0 family's conclusion (0, 0b, 0c, 0d, 0e):**
  - The one-breath canonical reader tops out near the majority class (0.37-0.38 frozen; 0.39-0.41 linear readout).
  - The cache (NB) holds 0.437.
  - The cross join was a real harm (fixed by ADD). The prior, dropout, map, names and cache-stacking do not reach the bar.
- **Next (named, per this pin's FAIL branch):** keep the cache as the FLOOR, a frozen counted resident of the Tree. Test whether the
  ORGANS add over it: pair messages / the M family (relations between mentions, which a per-mention cache cannot see), then Juliet.
  The reader's weights must be trained so their train-time outputs are not memorized: cross-fit or held-out stacking.

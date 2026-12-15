# Juliet headroom: how many answers survive the symbolic half of the relational loop? (zero-GPU) -- PREREG

Pinned 2026-12-15 before the read. The headroom corollary: measure what the symbolic side already decides before cooking the learned
side (Prism Form 1). It follows the two text probes, which showed that local word statistics read neither a numeral's role (+0.05)
nor its partner (AUC 0.64): whatever the breaths must decide is decided relationally. This asks how big that decision is when Juliet
does everything it can with no learning.
Theory lines: the bridge rule (only a proof prunes hard), atoms not graphs (the candidates are composed from the root transformation
atoms + − × ÷, never looked up as whole stored graphs), the alternation ruling.

## Feasibility (structure only, read before this pin)
- **Test problems (sha1 split):** 681 GSM8K problems. 22 have more than 5 givens, so they are out of scope.
- **Gold derivations, unrolled to trees over the givens:**
  - every given used exactly once: 257;
  - one reuse: 191;
  - more: 211.
  - The enumerator allows each given at most twice and at most one reuse in total, so 448 / 659 in-scope gold derivations fit.
  - No gold step needs a non-binary atom (k > 1 division or square root).
- **Witness, read before this pin:** with no positivity filter, among 403 untruncated problems whose gold derivation fits the space,
  the gold value is in the gold multiplicity's value set every time (0 misses). 47 truncated at 20,000 values per state.

## The read (`scripts/audit_juliet_headroom.py`)
- **Oracle mentions:** the gold givens are the leaves.
- **A (the candidate answers):** every given used, every intermediate > 0, the answer a positive integer (GSM8K keys are; a domain
  prior, not the key).
- **OCCAM:** the candidates at the smallest leaf count that yields any.

**Bars (read problems = in scope and untruncated):**
- **JW (VOID if broken):** 0 witness misses (read: PASS).
- **JH-1 THE SPACE IS SMALL:** median |A| <= 100. Prediction 40%.
- **JH-2 OCCAM NAMES IT:** the share of read problems whose OCCAM set is exactly {gold} >= 0.25. Prediction 30%. The ceiling is the
  ~39% whose gold uses each given once.
- **JH-3 (descriptive):** |A| quartiles, median log2|A| (bits the breaths must supply), gold in A, OCCAM median size, gold in OCCAM,
  truncations.

**Scope:**
- Oracle mentions (finding the numerals, implicit constants included, is not measured here).
- At most one reuse.
- Root atoms only.
- The positivity and integer priors are GSM8K-specific.

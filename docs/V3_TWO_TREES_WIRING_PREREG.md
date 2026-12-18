# Two trees, step 5: the wiring read: which printed numbers feed the first step? (zero-GPU; pinned 12-18)

**Motivation:** every two-trees read so far used ORACLE wiring (the gold graph's arguments). Wiring is the make-or-break unknown
(Neon). Test census: 2 givens 98 problems, 3 givens 318, 4 givens 167, 5 givens 64. Most problems with >= 3 givens have ONE leaf
step (two printed numbers combined; 271 of 318 at 3 givens); the rest of the graph chains derived results with the remaining
givens. This read measures the first and most text-anchored part: the LEAF PAIRS, plus each given's USE COUNT (reuse is part of
wiring). Chain wiring (which result joins which given next) is the following read.

## The instrument (scripts/audit_wiring.py)
- **Unit:** each unordered pair of distinct givens in a problem with >= 2 givens. Label: some rel factor takes exactly these two
  givens as its arguments (a leaf pair).
- **Features (from text only):** nearest-mention distance (bucketed and log), how many other numbers lie between, order in text,
  rank of this pair's distance among the problem's pairs, the bridge words (<= 8, numbers as #), the words right before and
  after each mention (+-2), whether both mentions precede the question, whether the two numbers' concept-plane units match
  (units as in V3_TWO_TREES_STEPS Amendment B), and the number of givens.
- **Arms:** ADJACENT (the pair with the fewest tokens between nearest mentions: the obvious heuristic) and TEXT (logistic
  regression; C in (0.1, 0.3, 1, 3) by train GroupKFold(5) per-problem top-1 precision).
- **Use count:** per given, the number of rel factors that take it as an argument (1 / 2 / 3+), classified from the same
  per-mention context words + its number of mentions (TEXT) vs the majority class.

## Measured (test; problems with >= 3 givens carry the bar, 2-given problems are trivial and reported apart)
- **TOP-1:** the top-scoring pair is a gold leaf pair (problems with >= 1 leaf pair).
- **LEAF-SET:** with the gold NUMBER of leaf pairs given (stated as oracle count), the top-k pairs equal the gold set exactly.
- Pair AUC; use-count accuracy vs majority; everything by number of givens.

## The fire rule (problems with >= 3 givens)
- **WIRING GO:** TEXT TOP-1 >= 0.80 and LEAF-SET >= 0.60: the first step's wiring is readable from text; the chain read follows.
- **WALL:** TEXT TOP-1 < 0.50 or LEAF-SET < 0.30: wiring, not direction, is the first job of the trees + notebook.
- **Else:** mixed. Descriptive: TEXT vs ADJACENT (is wiring more than proximity?).

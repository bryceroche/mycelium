"""Prism Form 1 — Juliet with labels (docs/V3_PRISM_FORM1_PREREG.md §2, §7 B4/B6). CPU, zero weights.
A candidate's score depends on its expression only through the labels it IMPLIES: each given's round-2 WL color and the pair labels.
Round 2 of a var depends only on its 1-hop factors (op, roles) and the round-0 kinds of their vars. So an expression's labels are a
function of its LABEL STATE:
  shapes: one per (leaf occurrence of given i in a factor) = (i, op, i's role, sibling kind G|U, result kind U|UQ)
  pairs : the given pairs that share a factor (i != j)
(a given used twice in one factor and a given used in two factors with given siblings give the same round-2 color: both are two
'arg' edges into factors colored op|arg:G,arg:G,res:..). The DP enumerates (value, label state) per multiplicity vector: exact under
max-over-expressions scoring, and its value sets equal the headroom enumerator's (FW-1). brute_sigs enumerates every expression tree
explicitly for the FW-3c witness; gold_sig maps the gold FNF tree into the same form.
Roles (B6): census_wl_trees roles, plus div's args are 'num' / 'den' (so a/b and b/a are not label-identical)."""
import hashlib, itertools, collections
from fractions import Fraction as F

CAP, EXTRA = 20000, 1


def H(s): return hashlib.sha1(s.encode()).hexdigest()[:16]


def role(op, j):
  if op == "sub": return "min" if j == 0 else "sbt"
  if op == "div": return "num" if j == 0 else "den"
  return "arg"


def wl2(facs, query, rounds=2):
  """census_wl_trees.wl with B6's div roles. facs: given + rel factors (FNF). query: a var or a set of vars (flag Q).
  Returns [round0, round1, round2] color dicts."""
  qs = query if isinstance(query, (set, frozenset)) else {query}
  rel = [f for f in facs if f["ftype"] == "rel"]; givens = {f["var"] for f in facs if f["ftype"] == "given"}
  vs = sorted({v for f in rel for v in f["args"] + [f["result"]]} | givens)
  col = {("v", v): ("G" if v in givens else "U") + ("Q" if v in qs else "") for v in vs}
  for i, f in enumerate(rel): col[("f", i)] = f["op"]
  adj = collections.defaultdict(list)
  for i, f in enumerate(rel):
    for j, a in enumerate(f["args"]):
      r = role(f["op"], j); adj[("f", i)].append((r, ("v", a))); adj[("v", a)].append((r, ("f", i)))
    adj[("f", i)].append(("res", ("v", f["result"]))); adj[("v", f["result"])].append(("res", ("f", i)))
  hist = [dict(col)]
  for _ in range(rounds):
    col = {n: H(col[n] + "|" + ",".join(sorted(r + ":" + col[m] for r, m in adj[n]))) for n in col}; hist.append(dict(col))
  return hist


EMPTY = ((), ())


def close(L, op, k1, k2, res):
  """Add the factor op(k1, k2) -> result kind res to label state L (kinds: ('g', i) or 'U')."""
  shapes, pairs = L; sh = list(shapes); pr = set(pairs)
  for j, (k, o) in enumerate(((k1, k2), (k2, k1))):
    if k != "U": sh.append((k[1], op, role(op, j), "U" if o == "U" else "G", res))
  if k1 != "U" and k2 != "U" and k1[1] != k2[1]: pr.add(tuple(sorted((k1[1], k2[1]))))
  return tuple(sorted(sh)), tuple(sorted(pr))


def merge(A, B): return tuple(sorted(A[0] + B[0])), tuple(sorted(set(A[1]) | set(B[1])))


def labels(L, n):
  """-> (round-2 color per given, frozenset of wired pairs). Mini graph: one factor per shape, fresh sibling / result vars."""
  facs = [dict(ftype="given", var=i) for i in range(n)]; nxt = n; qs = set()
  for i, op, rl, sk, res in L[0]:
    sib = nxt; nxt += 1
    if sk == "G": facs.append(dict(ftype="given", var=sib))
    args = [i, sib] if rl in ("arg", "min", "num") else [sib, i]
    facs.append(dict(ftype="rel", op=op, args=args, result=nxt))
    if res == "UQ": qs.add(nxt)
    nxt += 1
  h = wl2(facs, qs)
  return tuple(h[2][("v", i)] for i in range(n)), frozenset(L[1])


def enumerate_sigs(vals, pos=True):
  """E[m] = {value: {(L, top)}}; L = label state of the closed factors; top = the top node, either ('leaf', i) or
  (op, k1, k2) awaiting its result kind."""
  n = len(vals); E = {}
  for i, x in enumerate(vals):
    if pos and x <= 0: continue
    E[tuple(int(j == i) for j in range(n))] = {x: {(EMPTY, ("leaf", i))}}
  states = sorted((m for m in itertools.product(range(3), repeat=n) if sum(m) <= n + EXTRA), key=sum); trunc = False

  def kind(p): return ("g", p[1]) if p[0] == "leaf" else "U"

  def fin(L, p, res): return L if p[0] == "leaf" else close(L, *p, res)

  for m in states:
    if sum(m) < 2: continue
    out = collections.defaultdict(set); out.update({k: set(v) for k, v in E.get(m, {}).items()})
    for a in states:
      if not 1 <= sum(a) < sum(m) or any(a[j] > m[j] for j in range(n)): continue
      b = tuple(m[j] - a[j] for j in range(n))
      if a > b or a not in E or b not in E: continue
      for x, SA in E[a].items():
        for y, SB in E[b].items():
          for z, op, flip in ((x + y, "add", 0), (x - y, "sub", 0), (y - x, "sub", 1), (x * y, "mul", 0),
                              (x / y if y else None, "div", 0), (y / x if x else None, "div", 1)):
            if z is None or (pos and z <= 0): continue
            tgt = out[z]
            for la, pa in SA:
              for lb, pb in SB:
                (l1, p1), (l2, p2) = ((lb, pb), (la, pa)) if flip else ((la, pa), (lb, pb))
                tgt.add((merge(fin(l1, p1, "U"), fin(l2, p2, "U")), (op, kind(p1), kind(p2))))
          if len(out) > CAP: break
        if len(out) > CAP: trunc = True; break
      if len(out) > CAP: break
    if out: E[m] = dict(out)
  return E, trunc


def candidates(vals, pos=True):
  """-> ({value: set(final label state)} over every-given-used states with positive-integer values, trunc)."""
  E, trunc = enumerate_sigs(vals, pos)
  A = collections.defaultdict(set)
  for m, d in E.items():
    if min(m) < 1: continue
    for z, S in d.items():
      if z.denominator != 1: continue
      for L, p in S: A[z].add(L if p[0] == "leaf" else close(L, *p, "UQ"))
  return dict(A), trunc


def brute_sigs(vals, pos=True):
  """Witness only (small n): every expression tree explicitly, same space -> {value: set(final label state)}."""
  n = len(vals); T = {}
  for i, x in enumerate(vals):
    if not (pos and x <= 0): T[tuple(int(j == i) for j in range(n))] = [(x, ("g", i), None)]
  states = sorted((m for m in itertools.product(range(3), repeat=n) if sum(m) <= n + EXTRA), key=sum)
  for m in states:
    if sum(m) < 2: continue
    Lst = []
    for a in states:
      if not 1 <= sum(a) < sum(m) or any(a[j] > m[j] for j in range(n)): continue
      b = tuple(m[j] - a[j] for j in range(n))
      if a not in T or b not in T: continue
      for x, kx, ex in T[a]:
        for y, ky, ey in T[b]:
          for z, op in ((x + y, "add"), (x - y, "sub"), (x * y, "mul"), (x / y if y else None, "div")):
            if z is None or (pos and z <= 0): continue
            Lst.append((z, "U", (ex, ey, op, kx, ky)))
    if Lst: T[m] = Lst

  def lab(e, res):
    if e is None: return EMPTY
    ex, ey, op, kx, ky = e
    return close(merge(lab(ex, "U"), lab(ey, "U")), op, kx, ky, res)
  A = collections.defaultdict(set)
  for m, Lst in T.items():
    if min(m) < 1: continue
    for z, k, e in Lst:
      if z.denominator == 1: A[z].add(lab(e, "UQ"))
  return dict(A)


def gold_sig(fnf, query, gi):
  """The gold FNF graph as a label state, if it is an expression tree over the query's ancestors (each intermediate used once,
  every factor on the query path). gi: given var -> index. -> L or None (does not fit)."""
  rel = {f["result"]: f for f in fnf if f["ftype"] == "rel"}
  used = collections.Counter(a for f in rel.values() for a in f["args"] if a not in gi)
  if any(c > 1 for c in used.values()): return None
  seen = set()

  def walk(v, res):
    if v in gi: return EMPTY, ("g", gi[v])
    if v not in rel or v in seen: raise KeyError
    seen.add(v); f = rel[v]; (la, ka), (lb, kb) = (walk(a, "U") for a in f["args"])
    return close(merge(la, lb), f["op"], ka, kb, res), "U"
  try: L, k = walk(query, "UQ")
  except (KeyError, RecursionError): return None
  if seen != set(rel): return None
  return L

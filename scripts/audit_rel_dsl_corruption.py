"""Zero-GPU CORRUPTION TEST (docs/V3_REL_DSL_REDUNDANCY_PREREG.md): what does a symbolic forced-only propagator see when one factor of a
gold rel-DSL graph is wrong or missing, with and without one redundant constraint?

Corruptions (one per item per kind, rng 20261214 + item index):
  DROP    delete one rel factor (a missing step: what an under-reaching parse does)
  REWIRE  replace one var slot (an arg or the result) of one rel factor with another var of the item (a wrong co-reference / pointer)
  OP      change one rel factor's op to another of add / sub / mul (a wrong relation)
Propagator: givens known; repeatedly fire any rel factor with exactly one unknown var (RD.solve_for; None = not fireable); a factor whose
vars are all known is CHECKED (its equation evaluated in Fractions). Fixed point -> outcome:
  WIPEOUT  some checked factor is violated (a proof the graph is wrong)
  STALL    no violation; the query stays unknown
  SILENT   no violation; the query is known and != gold
  BENIGN   no violation; the query == gold
Redundancy arms:
  NONE      the corrupted graph as is (rel-DSL graphs are just-determined: #rel factors == #derived vars on every item)
  CHECKSUM  + one extra given: a random non-query derived var at its gold value (the text states an intermediate a second time)
  UNIT      + generic dimensions: each var gets an exponent vector in Z^3 drawn from the null space of the GOLD graph's balance equations
            (add/sub: every arg = result; mul: sum of args = result); a corrupted factor that does not balance = WIPEOUT. Static (no values);
            generous (a random member of all consistent unit systems; real text has coarser units).
Conflict core (CHECKSUM / NONE wipeouts): provenance = the factors used to derive each value; core = the violated factor + its vars'
provenance. By logic the core must contain the corrupted factor (every gold factor and gold given hold at the gold values): a WITNESS.
Usage: python scripts/audit_rel_dsl_corruption.py -> docs/artifacts/rel_dsl_corruption.json"""
import sys, json
from fractions import Fraction
import numpy as np
sys.path.insert(0, ".")
from mycelium import rel_dsl as RD

OPS3 = ("add", "sub", "mul")


def holds(f, val):
  a, r = f["args"], f["result"]; x = [val[u] for u in a]
  if f["op"] == "add": return sum(x, Fraction(0)) == val[r]
  if f["op"] == "sub": return x[0] - sum(x[1:], Fraction(0)) == val[r]
  p = Fraction(1)
  for t in x: p *= t
  return p == val[r]


def propagate(facs, query, extra=None):
  """-> (outcome-ish dict): value of query or None, first violated factor id or None, core (set of factor ids) or None."""
  val, prov = {}, {}
  for i, f in enumerate(facs):
    if f["ftype"] == "given": val[f["var"]] = Fraction(f["value"]); prov[f["var"]] = frozenset()
  if extra is not None:
    v, x = extra
    if v in val and val[v] != x: return dict(q=None, bad=-1, core=frozenset())
    val[v] = x; prov[v] = frozenset()
  rel = [i for i, f in enumerate(facs) if f["ftype"] == "rel"]; done = set()
  changed = True
  while changed:
    changed = False
    for i in rel:
      if i in done: continue
      f = facs[i]; vs = RD.fvars(f); unk = [u for u in set(vs) if u not in val]
      if not unk:
        done.add(i)
        if not holds(f, val):
          core = frozenset({i}).union(*[prov[u] for u in set(vs)])
          return dict(q=val.get(query), bad=i, core=core)
        continue
      if len(unk) == 1:
        x = RD.solve_for(f, unk[0], val)
        if x is None: continue
        val[unk[0]] = x; prov[unk[0]] = frozenset({i}).union(*[prov[u] for u in set(vs) if u != unk[0]]); done.add(i); changed = True
  return dict(q=val.get(query), bad=None, core=None)


def classify(r, gold):
  if r["bad"] is not None: return "WIPEOUT"
  if r["q"] is None: return "STALL"
  return "BENIGN" if r["q"] == gold else "SILENT"


def gold_values(t):
  val = {f["var"]: Fraction(f["value"]) for f in t["facs"] if f["ftype"] == "given"}
  plan = {v: t["ok"][v][0] for v in t["der"]}; pending = dict(plan)
  while pending:
    for v, i in list(pending.items()):
      f = t["facs"][i]
      if all(u in val for u in RD.fvars(f) if u != v):
        x = RD.solve_for(f, v, val); assert x is not None; val[v] = x; del pending[v]
  return val


def units(t, rng, k=3):
  """Exponent vectors (Fractions) per var: a random integer combination of the null space basis of the gold balance equations."""
  vs = sorted({v for f in t["facs"] for v in RD.fvars(f)}); ix = {v: i for i, v in enumerate(vs)}; n = len(vs); rows = []
  for f in t["facs"]:
    if f["ftype"] != "rel": continue
    if f["op"] in ("add", "sub"):
      for a in f["args"]:
        r = [Fraction(0)] * n; r[ix[a]] += 1; r[ix[f["result"]]] -= 1; rows.append(r)
    else:
      r = [Fraction(0)] * n
      for a in f["args"]: r[ix[a]] += 1
      r[ix[f["result"]]] -= 1; rows.append(r)
  M = [r[:] for r in rows]; piv = []; rank = 0
  for c in range(n):
    p = next((i for i in range(rank, len(M)) if M[i][c] != 0), None)
    if p is None: continue
    M[rank], M[p] = M[p], M[rank]; pv = M[rank][c]; M[rank] = [x / pv for x in M[rank]]
    for i in range(len(M)):
      if i != rank and M[i][c] != 0:
        kk = M[i][c]; M[i] = [x - kk * y for x, y in zip(M[i], M[rank])]
    piv.append(c); rank += 1
  free = [c for c in range(n) if c not in piv]; basis = []
  for fc in free:
    b = [Fraction(0)] * n; b[fc] = Fraction(1)
    for ri, pc in enumerate(piv): b[pc] = -M[ri][fc]
    basis.append(b)
  U = {v: [Fraction(0)] * k for v in vs}
  for d in range(k):
    co = rng.integers(-2, 3, size=len(basis))
    for j, b in enumerate(basis):
      for v in vs: U[v][d] += int(co[j]) * b[ix[v]]
  return U, len(basis)


def balanced(f, U):
  if f["ftype"] != "rel": return True
  if f["op"] in ("add", "sub"): return all(U[a] == U[f["result"]] for a in f["args"])
  s = [sum((U[a][d] for a in f["args"]), Fraction(0)) for d in range(len(U[f["result"]]))]
  return s == U[f["result"]]


def corrupt(t, kind, rng):
  facs = [dict(f, args=list(f["args"])) if f["ftype"] == "rel" else dict(f) for f in t["facs"]]
  rel = [i for i, f in enumerate(facs) if f["ftype"] == "rel"]; i = int(rng.choice(rel)); f = facs[i]
  if kind == "DROP": return facs[:i] + facs[i + 1:], None
  if kind == "OP": f["op"] = str(rng.choice([o for o in OPS3 if o != f["op"]])); return facs, i
  allv = sorted({v for g in facs for v in RD.fvars(g)}); slots = list(range(len(f["args"]) + 1)); s = int(rng.choice(slots))
  old = f["args"][s] if s < len(f["args"]) else f["result"]; new = int(rng.choice([v for v in allv if v != old]))
  if s < len(f["args"]): f["args"][s] = new
  else: f["result"] = new
  return facs, i


def main():
  tr, sh, mid, deep = RD.load_depth2(0.03125); out = {}; wit = dict(gold_ok=0, gold_n=0, drop_wrong=0, core_miss=0, core_n=0)
  for nm, S in (("mid", mid), ("deep", deep)):
    T = {f"{k}/{a}": dict(WIPEOUT=0, STALL=0, SILENT=0, BENIGN=0) for k in ("DROP", "REWIRE", "OP") for a in ("NONE", "CHECKSUM", "UNIT")}
    core_frac = []; trivial_units = 0
    for j, t in enumerate(S):
      gv = gold_values(t); r0 = propagate(t["facs"], t["query"]); wit["gold_n"] += 1
      wit["gold_ok"] += int(r0["bad"] is None and r0["q"] == t["gold"])
      rng = np.random.default_rng(20261214 + 7919 * j + (0 if nm == "mid" else 10 ** 6))
      U, nul = units(t, rng); trivial_units += int(nul == 0)
      cands = [v for v in t["der"] if v != t["query"]]; ck = int(rng.choice(cands)) if cands else None
      nrel = sum(f["ftype"] == "rel" for f in t["facs"])
      for kind in ("DROP", "REWIRE", "OP"):
        facs, ci = corrupt(t, kind, rng)
        base = propagate(facs, t["query"]); c0 = classify(base, t["gold"]); T[f"{kind}/NONE"][c0] += 1
        if kind == "DROP" and c0 in ("SILENT", "WIPEOUT"): wit["drop_wrong"] += 1
        rc = propagate(facs, t["query"], (ck, gv[ck])) if ck is not None else base; c1 = classify(rc, t["gold"])
        T[f"{kind}/CHECKSUM"][c1] += 1
        for r in (base, rc):
          if r["bad"] is not None and r["bad"] != -1 and ci is not None:
            wit["core_n"] += 1; wit["core_miss"] += int(ci not in r["core"]); core_frac.append(len(r["core"]) / nrel)
        cu = "WIPEOUT" if (ci is not None and not balanced(facs[ci], U)) else c0; T[f"{kind}/UNIT"][cu] += 1
    out[nm] = dict(n=len(S), table=T, unit_trivial_share=round(trivial_units / len(S), 4),
                   core_frac_mean=round(float(np.mean(core_frac)), 4) if core_frac else None, n_cores=len(core_frac))
    for k, v in T.items():
      harm = v["WIPEOUT"] + v["STALL"] + v["SILENT"]
      print(nm, f"{k:16s}", v, "| silent share of harmful", round(v["SILENT"] / harm, 4) if harm else None, flush=True)
    print(nm, "unit-trivial share", out[nm]["unit_trivial_share"], "| core size / rel factors", out[nm]["core_frac_mean"], "n", len(core_frac))
  out["witness"] = wit; print("WITNESS", wit)
  json.dump(out, open("docs/artifacts/rel_dsl_corruption.json", "w"), indent=1)


if __name__ == "__main__":
  main()

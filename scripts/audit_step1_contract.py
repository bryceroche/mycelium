"""Zero-GPU STEP-1 CONTRACT CENSUS (docs/STEP1_INTERFACE_CONTRACT.md): how much of the banked annotated corpus fits the graph schema
NOBIAS consumes (given + rel add/sub/mul, <= 24 vars / factors, forced propagation reaches the custody key), as is, after exact
macro/pct rewrites, and with forward-only ops (fdiv / mod / sel) admitted.

Source: .cache/form_mix_pm35c.jsonl (the 50,653-row mix the banked rel-DSL census read; .cache/rel_dsl_census.txt).
Classes, read on PRIMITIVES after the registry expansion (mycelium.macros.expand_graph; FRAC_OF = (a*x)//k carries an fdiv): NATIVE,
mul/add/sub with fresh constant givens and fresh intermediates), FORWARD (any fdiv / mod / sel: not invertible; admitted as directed
factors that fire only result-from-inputs), OTHER.
Witness: the NATIVE class reproduced the banked census (FIXTURE 23000, nogold 11717, off_key 1029, not_forced 2004) before the
zeroed-vector fence in custody_gold (12-15); with it: FIXTURE 22995, nogold 12759, off_key 0, not_forced 1996.
Rewrite exactness: every rewritten factor set holds at the row's solution vector iff the original did (identity check, not grading).
Usage: python scripts/audit_step1_contract.py -> docs/artifacts/step1_contract_census.json"""
import sys, json, collections
from fractions import Fraction as F
sys.path.insert(0, ".")
from mycelium import rel_dsl as RD
from mycelium.custody_gold import row_gold, is_pen_row
from mycelium.macros import expand_graph

SRC = ".cache/form_mix_pm35c.jsonl"; OPS = ("add", "mul", "sub"); VMAX = FMAX = 24
REWRITABLE = {"pct"}; FORWARD = {"fdiv", "mod", "sel"}   # classes are read AFTER the lawful macro expansion


def kind(f):
  if f["ftype"] == "given": return "given"
  if f["ftype"] == "rel": return "rel" if f.get("op") in OPS else "rel:" + str(f.get("op"))
  if f["ftype"] == "macro": return "macro:" + str(f.get("name"))
  return f["ftype"]


def rewrite(facs, nv):
  """Primitive factors (after mycelium.macros.expand_graph, the registry's lawful expander) -> rel-DSL schema + directed forward
  factors. pct (a*100 == p*b, csp_domains LTYPE_PCT) -> mul(given p/100, b) = a. Fresh vars from nv upward."""
  out = []; nxt = [nv]
  def const(x): v = nxt[0]; nxt[0] += 1; out.append(dict(ftype="given", var=v, value=str(F(x)))); return v
  for f in facs:
    k = kind(f)
    if k in ("given", "rel"): out.append({a: f[a] for a in ("ftype", "var", "value", "op", "args", "result") if a in f})
    elif k == "pct": out.append(dict(ftype="rel", op="mul", args=[const(F(f["p"], 100)), f["args"][1]], result=f["args"][0]))
    elif k in ("fdiv", "mod"): out.append(dict(ftype="fwd", fn=k, args=[f["var"]], k=f["k"], result=f["result"]))
    elif k == "sel": out.append(dict(ftype="fwd", fn="sel_" + f["sel"], args=list(f["args"]), result=f["result"]))
    else: raise ValueError(k)
  return out, nxt[0]


def fwd_eval(f, x):
  if f["fn"] == "fdiv": return F(x[0] // f["k"])
  if f["fn"] == "mod": return F(x[0] % f["k"])
  if f["fn"] == "sel_smaller": return min(x)
  if f["fn"] == "sel_larger": return max(x)
  par = 0 if f["fn"] == "sel_even" else 1; c = [v for v in x if v.denominator == 1 and v.numerator % 2 == par]
  return c[0] if len(c) == 1 else None


def fv(f): return RD.fvars(f) if f["ftype"] != "fwd" else list(f["args"]) + [f["result"]]


def propagate(facs, q):
  """Census propagation (parallel rounds, conflicts fatal) with directed forward factors. -> (val, rnd, err)."""
  val, rnd = {}, {}
  for f in facs:
    if f["ftype"] == "given": val[f["var"]] = F(f["value"]); rnd[f["var"]] = 0
  t = 0
  while True:
    t += 1; new = {}
    for f in facs:
      if f["ftype"] == "given": continue
      unk = {u for u in fv(f) if u not in val}
      if len(unk) != 1: continue
      v = unk.pop()
      if f["ftype"] == "fwd":
        if v != f["result"]: continue
        x = fwd_eval(f, [val[a] for a in f["args"]])
      else: x = RD.solve_for(f, v, val)
      if x is None: continue
      if v in new and new[v] != x: return val, rnd, "conflict"
      new[v] = x
    if not new: return val, rnd, None
    for v, x in new.items(): val[v] = x; rnd[v] = t


def holds_all(facs, s):
  try:
    for f in facs:
      if f["ftype"] == "given": continue
      x = [F(s[a]) for a in f["args"]]; r = F(s[f["result"]])
      if f["ftype"] == "fwd": ok = fwd_eval(f, x) == r
      else: ok = (sum(x) if f["op"] == "add" else x[0] - sum(x[1:]) if f["op"] == "sub" else __import__("math").prod(x)) == r
      if not ok: return False
    return True
  except IndexError: return None


def main():
  T = collections.defaultdict(collections.Counter); ident = collections.Counter(); depth = collections.defaultdict(collections.Counter)
  fwd_kinds = collections.Counter()
  for l in open(SRC):
    r = json.loads(l); raw = r["factors"]; macro = any(f["ftype"] == "macro" for f in raw)
    used = max([v for f in raw for v in (([f["var"]] if "var" in f else []) + list(f.get("args", [])) + list(f.get("xs", [])) +
               [f[a] for a in ("result", "x", "y") if a in f])] + [r["query_var"]]) + 1
    fs, used = expand_graph(raw, used); ks = {kind(f) for f in fs} - {"given", "rel"}
    s0 = r.get("solution"); zero = bool(s0) and not any(s0) and not is_pen_row(r)
    cls = ("NATIVE" if not macro else "MACRO-NATIVE") if not ks else "REWRITE" if ks <= REWRITABLE else "FORWARD" if ks <= REWRITABLE | FORWARD else "OTHER"
    if cls == "FORWARD": fwd_kinds.update(k for k in ks if k in FORWARD)
    if cls == "OTHER": T[cls]["n"] += 1; continue
    new, nv = rewrite(fs, used)
    s = r.get("solution")
    if cls != "NATIVE" and s and not zero:                       # identity on NON-degenerate solution vectors only
      val = {i: F(x) for i, x in enumerate(s)}
      for _ in range(3):
        for f in new:
          if f["ftype"] == "given" and f["var"] not in val: val[f["var"]] = F(f["value"])
          elif f["ftype"] == "rel" and f["result"] not in val and all(a in val for a in f["args"]): val[f["result"]] = RD.solve_for(f, f["result"], val)
          elif f["ftype"] == "fwd" and f["result"] not in val and all(a in val for a in f["args"]): val[f["result"]] = fwd_eval(f, [val[a] for a in f["args"]])
      ident[(cls, holds_all(new, [val.get(i) for i in range(nv)]) if all(val.get(i) is not None for i in range(nv)) else "unextended")] += 1
    if zero and cls != "NATIVE": T[cls]["nokey(zeroed solution)"] += 1; continue
    if nv > VMAX or len(new) > FMAX: T[cls]["over24"] += 1; continue
    try: gold = F(row_gold(r))
    except (KeyError, ValueError, IndexError): T[cls]["nogold"] += 1; continue
    val, rnd, err = propagate(new, r["query_var"])
    if err: T[cls][err] += 1; continue
    if r["query_var"] not in val: T[cls]["not_forced"] += 1; continue
    if val[r["query_var"]] != gold: T[cls]["off_key"] += 1; continue
    T[cls]["FIXTURE"] += 1; T[cls]["FIXTURE_from_zeroed_key"] += int(zero); depth[cls][min(rnd[r["query_var"]], 8)] += 1
  out = dict(table={k: dict(v) for k, v in T.items()}, rewrite_identity={str(k): v for k, v in ident.items()},
             depth={k: dict(sorted(v.items())) for k, v in depth.items()}, forward_kinds=dict(fwd_kinds))
  for k, v in out.items(): print(k, v)
  json.dump(out, open("docs/artifacts/step1_contract_census.json", "w"), indent=1)


if __name__ == "__main__":
  main()

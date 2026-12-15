"""THE STEP-1 -> STEP-2 INTERFACE CONTRACT, as a machine (docs/STEP1_INTERFACE_CONTRACT.md). Any Step-1 emitter's graph passes
validate() before NOBIAS or the certifier sees it; split() divides it into what NOBIAS reads and what only the certifier reads.

A graph (dict):
  n_vars    int, <= VMAX (24)
  query     var id
  factors   list, <= FMAX (24) after expansion; each one of
              {"ftype": "given", "var": v, "value": "<exact rational>"}
              {"ftype": "rel", "op": "add"|"sub"|"mul", "args": [v, ...] (repeats allowed), "result": v}
                 add: sum(args) = result; sub: args[0] - sum(args[1:]) = result; mul: prod(args) = result
              {"ftype": "macro", ...}  registry vocabulary (mycelium/macros.py); expanded HERE, never seen by the solver
              {"ftype": "pct", "args": [a, b], "p": int}  a*100 == p*b; rewritten HERE to mul(given p/100, b) = a
              {"ftype": "fdiv"|"mod", "var": v, "k": int, "result": v} / {"ftype": "sel", "sel": ..., "args": [...], "result": v}
                 FORWARD-ONLY (v2): valid schema, but NOBIAS as trained cannot read them -> split() refuses (V2_PENDING)
            optional per factor: "conf" (float, the emitter's confidence), "spans" (text provenance), "unit" (exponent vector)
  restate   optional list of [var, "<exact rational>"]: values the text states a second time (the checksum channel)
Certifier-only fields (unit, restate, conf, given values) never enter the reasoning state (the alternation ruling: certificates are
written back, never raw values)."""
from fractions import Fraction
from mycelium import rel_dsl as RD
from mycelium.macros import expand_graph

VMAX = FMAX = 24
OPS = ("add", "sub", "mul")
FORWARD = ("fdiv", "mod", "sel")


def _vars(f):
  if f["ftype"] in ("given", "fdiv", "mod"): return [f["var"]] + ([f["result"]] if "result" in f else [])
  return list(f.get("args", [])) + [f["result"]]


def normalize(g):
  """Expand macros (registry) and rewrite pct. -> (factors, n_vars). Pure; the solver-facing graph contains no macro and no pct."""
  fs, nv = expand_graph(g["factors"], g["n_vars"]); out = []
  for f in fs:
    if f["ftype"] == "pct":
      out.append({"ftype": "given", "var": nv, "value": str(Fraction(f["p"], 100))})
      out.append(dict({k: f[k] for k in ("conf", "spans") if k in f}, ftype="rel", op="mul", args=[nv, f["args"][1]], result=f["args"][0]))
      nv += 1
    else: out.append(f)
  return out, nv


def validate(g):
  """-> list of error strings (empty = valid). Schema + size + forced reach of the query (the precondition NOBIAS was trained on)."""
  err = []
  try: fs, nv = normalize(g)
  except (AssertionError, KeyError) as e: return [f"expand: {e!r}"]
  if nv > VMAX: err.append(f"n_vars {nv} > {VMAX}")
  if len(fs) > FMAX: err.append(f"factors {len(fs)} > {FMAX}")
  for i, f in enumerate(fs):
    t = f.get("ftype")
    if t == "rel" and f.get("op") not in OPS: err.append(f"factor {i}: op {f.get('op')}")
    elif t not in ("given", "rel") + FORWARD: err.append(f"factor {i}: ftype {t}")
    elif any(not (0 <= v < nv) for v in _vars(f)): err.append(f"factor {i}: var out of range")
  if not (0 <= g["query"] < nv): err.append("query out of range")
  if err: return err
  val = {f["var"]: Fraction(f["value"]) for f in fs if f["ftype"] == "given"}; changed = True
  while changed:
    changed = False
    for f in fs:
      if f["ftype"] != "rel": continue
      unk = [u for u in set(RD.fvars(f)) if u not in val]
      if len(unk) == 1:
        x = RD.solve_for(f, unk[0], val)
        if x is not None: val[unk[0]] = x; changed = True
  if g["query"] not in val and not any(f["ftype"] in FORWARD for f in fs): err.append("query not forced")
  return err


def split(g):
  """-> (nobias_item, certifier) for a VALID v1 graph. nobias_item = the rel-DSL row form NOBIAS reads (facs, query, der, ok);
  certifier = everything only the executor / solver may read (given values, restatements, units, confidences)."""
  fs, nv = normalize(g)
  if any(f["ftype"] in FORWARD for f in fs): raise ValueError("V2_PENDING: forward-only factors need a NOBIAS form that reads them")
  facs = [{k: f[k] for k in ("ftype", "var", "value", "op", "args", "result") if k in f} for f in fs]
  val = {f["var"]: Fraction(f["value"]) for f in facs if f["ftype"] == "given"}; rnd = {v: 0 for v in val}; ok = {}; t = 0
  while True:                                            # parallel forced rounds (the census's set-valued target)
    t += 1; new = {}
    for i, f in enumerate(facs):
      if f["ftype"] != "rel": continue
      unk = {u for u in RD.fvars(f) if u not in val}
      if len(unk) != 1: continue
      v = unk.pop(); x = RD.solve_for(f, v, val)
      if x is not None: new.setdefault(v, (x, set()))[1].add(i)
    if not new: break
    for v, (x, fset) in new.items(): val[v] = x; rnd[v] = t; ok[v] = sorted(fset)
  der = sorted(v for v in val if rnd[v] > 0)
  item = dict(facs=facs, query=g["query"], der=der, ok=ok, n_vars=nv)
  cert = dict(restate=g.get("restate", []), units={i: f["unit"] for i, f in enumerate(fs) if "unit" in f},
              conf={i: f["conf"] for i, f in enumerate(fs) if "conf" in f})
  return item, cert

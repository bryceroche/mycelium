"""The relation-DSL task (structure-native; no words): data, depth split, batching and the exact executor (Juliet for this task).

A slim numpy extraction of the banked harness (binding-comprehension branch: scripts/rel_dsl_census.py, rel_dsl_breath.py,
rel_dsl_organs.py, rel_dsl_tg.py), kept identical in splits, encoding, symbol draws and grading so banked comparators stand.
Input = the GOLD factor graph as anonymous symbols (fresh random symbol ids per read, given values withheld, tokens a SET).
Output = for every derived var, which incident factor determines it. Graded by the exact executor (Fractions, gold values):
the plan must be acyclic, each step solvable when it fires, and the query value must equal the custody key.
Rows: .cache/rel_dsl_rows.jsonl (built by the history's rel_dsl_census.py; tag pre-bt-cleanup-2026-12-12).
"""
from __future__ import annotations
import hashlib, json, math
from fractions import Fraction
import numpy as np

VMAX, FMAX, NID = 24, 24, 32
OPS = {"given": 0, "add": 1, "mul": 2, "sub": 3}
ROWS = ".cache/rel_dsl_rows.jsonl"


def h(s): return int(hashlib.sha1(s.encode()).hexdigest(), 16)


# ---- the exact executor ------------------------------------------------------------------------------------------------------
def fvars(f): return [f["var"]] if f["ftype"] == "given" else list(f["args"]) + [f["result"]]


def _prod(x):
  p = Fraction(1)
  for t in x: p *= t
  return p


def _isqrt(q):
  if q.denominator != 1: return None
  s = math.isqrt(q.numerator); return Fraction(s) if s * s == q.numerator else None


def solve_for(f, v, val):
  if f["ftype"] == "given": return Fraction(f["value"]) if f["var"] == v else None
  a, r = list(f["args"]), f["result"]; op = f["op"]
  if v == r and v not in a:
    x = [val[u] for u in a]
    return sum(x, Fraction(0)) if op == "add" else (x[0] - sum(x[1:], Fraction(0))) if op == "sub" else _prod(x)
  if v in a and v != r and r in val:
    k = a.count(v); rest = [val[u] for u in a if u != v]; R = val[r]
    if op == "add": return (R - sum(rest, Fraction(0))) / k
    if op == "mul":
      p = _prod(rest)
      if p == 0: return None
      q = R / p
      if k == 1: return q
      if k == 2 and q >= 0: return _isqrt(q)
      return None
    if op == "sub" and k == 1:
      if a[0] == v: return R + sum(rest, Fraction(0))
      return val[a[0]] - R - sum((val[u] for u in a[1:] if u != v), Fraction(0))
  return None


def execute(facs, plan, query):
  """plan: {var: factor id}. Fires factors as their inputs become known; returns the query value or None."""
  val = {f["var"]: Fraction(f["value"]) for f in facs if f["ftype"] == "given"}; pending = {v: i for v, i in plan.items() if v not in val}
  while pending:
    fired = False
    for v, i in list(pending.items()):
      f = facs[i]
      if v not in fvars(f): return None
      if any(u not in val for u in fvars(f) if u != v): continue
      x = solve_for(f, v, val)
      if x is None: return None
      val[v] = x; del pending[v]; fired = True
    if not fired: return None
  return val.get(query)


def result_plan(t):
  plan = {}
  for v in t["der"]:
    rs = [i for i, f in enumerate(t["facs"]) if f["ftype"] == "rel" and f["result"] == v]
    an = [i for i, f in enumerate(t["facs"]) if f["ftype"] == "rel" and v in fvars(f)]
    plan[v] = (rs or an)[0]
  return plan


# ---- the hard depth split (RD_SPLIT=depth2) ------------------------------------------------------------------------------------
def load_depth2(cov: float):
  """-> train (non-VAL, depth <= 2, first cov share in sha1 order), shallow (VAL, depth <= 2), mid (depth 3..4), deep (depth 5..9)."""
  first = {}
  for l in open(ROWS):
    t = json.loads(l)
    if t["split"] != "train": continue
    t["ok"] = {int(k): v for k, v in t["ok"].items()}; t["gold"] = Fraction(t["gold"]); first.setdefault(t["sdig"], t)
  items = sorted(first.values(), key=lambda t: h(t["sdig"]))
  isval = lambda t: h(t["sdig"]) % 5 == 0
  tr = [t for t in items if not isval(t) and t["depth"] <= 2]
  return (tr[:max(1, int(round(cov * len(tr))))], [t for t in items if isval(t) and t["depth"] <= 2],
          [t for t in items if 3 <= t["depth"] <= 4], [t for t in items if 5 <= t["depth"] <= 9])


# ---- encoding + batching (numpy; trims to the batch's widest item, pads to buckets of 8) --------------------------------------
def encode(t):
  vf = np.zeros(VMAX, np.int64); vm = np.zeros(VMAX, bool); fo = np.zeros(FMAX, np.int64); fm = np.zeros(FMAX, bool)
  A = np.zeros((FMAX, VMAX), np.float32); Rz = np.zeros((FMAX, VMAX), np.float32); Mz = np.zeros((FMAX, VMAX), np.float32)
  for i, f in enumerate(t["facs"]):
    fm[i] = True; fo[i] = OPS["given"] if f["ftype"] == "given" else OPS[f["op"]]
    if f["ftype"] == "given": Rz[i, f["var"]] = 1; vf[f["var"]] |= 1; vm[f["var"]] = True; continue
    for a in f["args"]: A[i, a] += 1; vm[a] = True
    Rz[i, f["result"]] = 1; vm[f["result"]] = True
    if f["op"] == "sub": Mz[i, f["args"][0]] = 1
  vf[t["query"]] |= 2; vm[t["query"]] = True
  pm = np.zeros((VMAX, FMAX), bool); tg = np.zeros((VMAX, FMAX), bool); dv = np.zeros(VMAX, bool)
  for v in t["der"]:
    dv[v] = True
    for i, f in enumerate(t["facs"]):
      if f["ftype"] == "rel" and v in f["args"] + [f["result"]]: pm[v, i] = True
    for i in t["ok"][v]: tg[v, i] = True
  return vf, vm, fo, fm, A, Rz, Mz, pm, tg, dv


DIMS = ["V", "V", "F", "F", "FV", "FV", "FV", "VF", "VF", "V"]


def batch(items, rng, bucket: int = 8, fixed: bool = False):
  """-> (arrays [vf vm fo fm A Rz Mz pm tg dv], ids): same symbol draws as the harness (rng.permutation(NID)[:VMAX] per item)."""
  E = [encode(t) for t in items]
  ids = np.stack([rng.permutation(NID)[:VMAX] for _ in items])
  nv = int(max(np.nonzero(e[1])[0].max() for e in E)) + 1; nf = max(len(t["facs"]) for t in items)
  NV, NF = (VMAX, FMAX) if fixed else (-(-nv // bucket) * bucket, -(-nf // bucket) * bucket)   # fixed: one shape = one JIT
  cut = {"V": nv, "F": nf}; tgt = {"V": NV, "F": NF}; out = []
  for k, d in enumerate(DIMS):
    a = np.stack([e[k][tuple(slice(None, cut[c]) for c in d)] for e in E])
    out.append(np.pad(a, [(0, 0)] + [(0, tgt[c] - a.shape[i + 1]) for i, c in enumerate(d)]))
  return out, np.pad(ids[:, :nv], [(0, 0), (0, NV - nv)])


def score_plans(items, lg_last):
  """lg_last: (B, V, F) logits of the last breath; the argmax plan per derived var, graded by the executor."""
  return [execute(t["facs"], {v: int(lg_last[k, v].argmax()) for v in t["der"]}, t["query"]) == t["gold"] for k, t in enumerate(items)]

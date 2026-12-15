"""Zero-GPU JULIET HEADROOM (docs/V3_JULIET_HEADROOM_PREREG.md): the symbolic half of the relational loop, with NO learning. Given a
GSM8K problem's given values (oracle mentions = the gold givens) and only the root transformation atoms (+ - x /), how many candidate
answers survive exact checks? That is the space the learned breaths must disambiguate (the headroom corollary: measure before cooking).
Enumerator: E[m] = values reachable by expression trees whose leaves use given i exactly m_i times (m_i in 0..2, total leaves <=
n_givens + 1: at most one reuse; 448 / 659 in-scope gold derivations fit), by DP over multiplicity vectors; binary ops a+b, a-b, b-a, a*b, a/b, b/a (division by zero skipped). Per state at most CAP values (else TRUNC).
Candidates A = values in E[m] with every m_i >= 1 (every given used), every intermediate > 0 (POS), and the value a positive integer.
OCCAM = candidates at the smallest total leaf count that yields any candidate.
Gold multiplicity: forced propagation tracks for each var the multiplicity vector of givens it rests on (mult[v] = sum over the factor's
other vars); a step dividing by an arg multiplicity k > 1 or taking a square root is NONBINARY (outside the enumerator's atoms).
Test problems = sha1(pkey) % 5 == 0 among the GSM8K rel-DSL train rows (one structure per problem).
Usage: python scripts/audit_juliet_headroom.py -> docs/artifacts/juliet_headroom.json"""
import os, sys, json, math, hashlib, itertools, collections
from fractions import Fraction as F
import numpy as np
sys.path.insert(0, ".")
from mycelium import rel_dsl as RD

CAP, MAXG, EXTRA = 20000, 5, 1   # EXTRA: total leaves <= n_givens + EXTRA (at most one reuse)


def gold_mult(t, gi):
  n = len(gi); mult = {v: tuple(int(j == gi[v]) for j in range(n)) for v in gi}; val = {f["var"]: F(f["value"]) for f in t["facs"] if f["ftype"] == "given"}
  nonbin = False; changed = True
  while changed:
    changed = False
    for f in t["facs"]:
      if f["ftype"] != "rel": continue
      vs = RD.fvars(f); unk = [u for u in set(vs) if u not in val]
      if len(unk) != 1: continue
      v = unk[0]; x = RD.solve_for(f, v, val)
      if x is None: continue
      if v in f["args"] and f["args"].count(v) > 1: nonbin = True
      others = [u for u in vs if u != v]
      mult[v] = tuple(sum(mult[u][j] for u in others) for j in range(n)); val[v] = x; changed = True
  return mult, val, nonbin


def enumerate_vals(vals, pos):
  n = len(vals); E = {}
  for i, x in enumerate(vals):
    if pos and x <= 0: continue
    E[tuple(int(j == i) for j in range(n))] = {x}
  states = sorted((m for m in itertools.product(range(3), repeat=n) if sum(m) <= n + EXTRA), key=sum); trunc = False
  for m in states:
    if sum(m) < 2: continue
    out = set(E.get(m, set()))
    for a in states:
      if not 1 <= sum(a) < sum(m) or any(a[j] > m[j] for j in range(n)): continue
      b = tuple(m[j] - a[j] for j in range(n))
      if a > b or a not in E or b not in E: continue
      for x in E[a]:
        for y in E[b]:
          for z in (x + y, x - y, y - x, x * y, x / y if y else None, y / x if x else None):
            if z is None or (pos and z <= 0): continue
            out.add(z)
          if len(out) > CAP: break
        if len(out) > CAP: trunc = True; break
      if len(out) > CAP: break
    if out: E[m] = out
  return E, trunc


def main():
  seen = set(); R = collections.Counter(); sizes, occ_sizes, bits = [], [], []; occam_unique = 0; occam_hit = 0; nread = 0
  for l in open(".cache/rel_dsl_rows.jsonl"):
    t = json.loads(l)
    if t["split"] != "train" or not str(t.get("pkey", "")).startswith("gsm8k:") or t["pkey"] in seen: continue
    seen.add(t["pkey"])
    if int(hashlib.sha1(t["pkey"].encode()).hexdigest(), 16) % 5: continue
    R["test"] += 1; giv = [f for f in t["facs"] if f["ftype"] == "given"]
    if len(giv) > MAXG: R["out_of_scope_givens"] += 1; continue
    gi = {f["var"]: i for i, f in enumerate(giv)}; vals = [F(f["value"]) for f in giv]; gold = F(t["gold"])
    mult, gval, nonbin = gold_mult(t, gi); mq = mult[t["query"]]
    # WITNESS: no positivity; gold's own multiplicity vector must contain the gold value
    if not nonbin and max(mq) <= 2 and sum(mq) <= len(giv) + EXTRA:
      E0, tr0 = enumerate_vals(vals, pos=False)
      if tr0: R["witness_trunc"] += 1
      else: R["witness_n"] += 1; R["witness_miss"] += int(gold not in E0.get(mq, set()))
    else: R["gold_outside_space"] += 1
    if os.environ.get("WITNESS_ONLY") == "1": continue
    E, tr = enumerate_vals(vals, pos=True)
    if tr: R["read_trunc"] += 1; continue
    full = [m for m in E if min(m) >= 1]
    A = {x for m in full for x in E[m] if x.denominator == 1}
    nread += 1; R["gold_in_A"] += int(gold in A); sizes.append(len(A)); bits.append(math.log2(len(A)) if A else float("nan"))
    if A:
      smin = min(sum(m) for m in full if any(x.denominator == 1 for x in E[m]))
      O = {x for m in full if sum(m) == smin for x in E[m] if x.denominator == 1}; occ_sizes.append(len(O))
      occam_hit += int(gold in O); occam_unique += int(O == {gold})
  if os.environ.get("WITNESS_ONLY") == "1": print("WITNESS", dict(R)); return
  out = dict(counts=dict(R), n_read=nread,
             A_median=float(np.median(sizes)), A_p25=float(np.percentile(sizes, 25)), A_p75=float(np.percentile(sizes, 75)),
             bits_median=round(float(np.nanmedian(bits)), 3), gold_in_A=round(R["gold_in_A"] / nread, 4),
             occam_median=float(np.median(occ_sizes)), occam_gold_in=round(occam_hit / nread, 4), occam_unique_gold=round(occam_unique / nread, 4))
  for k, v in out.items(): print(k, v)
  json.dump(out, open("docs/artifacts/juliet_headroom.json", "w"), indent=1)


if __name__ == "__main__":
  main()

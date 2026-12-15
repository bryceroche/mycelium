"""Prism Form 1 — Juliet precompute + witnesses FW-1 and FW-3 (docs/V3_PRISM_FORM1_PREREG.md §3, §7 B6). CPU, zero weights.
Per fixture problem: candidates (positive-integer values, every given used, intermediates > 0, at most one reuse) with every distinct
LABEL SIGNATURE (round-2 color per given, wired pair bitmask) that produces each value -> .cache/prism_f1_juliet/<i>.npz.
FW-1: on every problem, the candidate VALUE set equals the banked headroom enumerator's (scripts/audit_juliet_headroom.enumerate_vals),
truncation flags agree, and on the headroom read set (test, <= 5 givens, not truncated) gold-in-A matches the banked 0.911 over 595.
FW-3a: for every problem whose gold FNF graph is an expression tree in the space (gold_sig fits), the gold signature's implied labels
equal the fixture's gold r2 colors and gold pair labels.
FW-3b: on those problems inside the space (every given used, m_i <= 2, at most one reuse, positive intermediates; not truncated), the gold signature is among the enumerated signatures of the gold value.
FW-3c: on every problem with <= 3 givens, the signature DP equals explicit enumeration of every expression tree (prism_juliet.brute_sigs).
Usage: python scripts/audit_prism_juliet.py [WORKERS=6] -> docs/artifacts/prism_juliet.json"""
import os, sys, json, collections, multiprocessing as mp
from fractions import Fraction as F
import numpy as np
sys.path.insert(0, "scripts")
import prism_juliet as PJ
from audit_juliet_headroom import enumerate_vals

JMAX = 4                  # B7: labelled Juliet on <= 4 givens
OUT = ".cache/prism_f1_juliet"


def in_space(r, gi):
  """The gold tree is inside the enumerator's space: every given used, m_i <= 2, leaves <= n + EXTRA, every intermediate > 0."""
  rel = {f["result"]: f for f in r["fnf"] if f["ftype"] == "rel"}; m = collections.Counter(); ok = [True]
  val = {v: F(x) for v, x in zip(r["givens"], r["values"])}; n = len(gi)

  def w(v):
    if v in gi: m[gi[v]] += 1; return val[v]
    f = rel[v]; x, y = (w(a) for a in f["args"])
    z = {"add": x + y, "sub": x - y, "mul": x * y, "div": x / y if y else None}[f["op"]]
    if z is None or z <= 0: ok[0] = False; return F(1)
    return z
  w(r["query"])
  return ok[0] and all(m[k] >= 1 for k in range(n)) and max(m.values()) <= 2 and sum(m.values()) <= n + PJ.EXTRA


def job(arg):
  i, r = arg; n = len(r["values"]); vals = [F(v) for v in r["values"]]; res = dict(i=i, n=n, test=r["test"], pkey=r["pkey"])
  E0, tr0 = enumerate_vals(vals, True)
  A0 = {x for m, S in E0.items() if min(m) >= 1 for x in S if x.denominator == 1}
  res.update(trunc0=tr0, juliet=n <= JMAX and not tr0)
  if not res["juliet"]:          # B7: no labelled Juliet (> JMAX givens or value-truncated); S corners write nothing
    res.update(trunc=tr0, vals_equal=True, gold_in=F(r["gold"]) in A0, nA=len(A0), nsig=0, fit=PJ.gold_sig(r["fnf"], r["query"],
               {v: k for k, v in enumerate(r["givens"])}) is not None, space=False, fw3b=True)
    if res["fit"]:
      gs = PJ.gold_sig(r["fnf"], r["query"], {v: k for k, v in enumerate(r["givens"])}); col, pairs = PJ.labels(gs, n)
      pidx = {(a, b): k for k, (a, b, _) in enumerate(r["pairs"])}
      res["fw3a"] = list(col) == r["r2"] and {pidx[p] for p in pairs} == {k for k, (_, _, y) in enumerate(r["pairs"]) if y}
    return res
  A, tr = PJ.candidates(vals)
  res.update(trunc=tr, vals_equal=set(A) == A0, gold_in=F(r["gold"]) in A, nA=len(A))
  if n <= 3: res["fw3c"] = PJ.brute_sigs(vals) == A          # the signature DP equals explicit expression enumeration
  gi = {v: k for k, v in enumerate(r["givens"])}; gs = PJ.gold_sig(r["fnf"], r["query"], gi)
  pidx = {(a, b): k for k, (a, b, _) in enumerate(r["pairs"])}
  if gs is not None:
    col, pairs = PJ.labels(gs, n)
    res["fit"] = True; res["fw3a"] = list(col) == r["r2"] and {pidx[p] for p in pairs} == {k for k, (_, _, y) in enumerate(r["pairs"]) if y}
    res["space"] = in_space(r, gi); res["fw3b"] = gs in A.get(F(r["gold"]), set())
  else: res["fit"] = False
  vs, cols, pm = [], [], []
  for k, (z, S) in enumerate(sorted(A.items())):
    for c, p in {PJ.labels(s, n) for s in S}:
      vs.append(k); cols.append([int(h, 16) for h in c]); pm.append(sum(1 << pidx[q] for q in p))
  np.savez_compressed(f"{OUT}/{i}.npz", values=np.array([str(z) for z in sorted(A)]), sig_value=np.array(vs, np.int32),
                      sig_r2=np.array(cols, np.uint64).reshape(-1, n), sig_pairs=np.array(pm, np.int32), trunc=tr)
  res["nsig"] = len(vs)
  return res


def main():
  os.makedirs(OUT, exist_ok=True)
  rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]
  jobs = sorted(enumerate(rows), key=lambda x: -len(x[1]["values"]))
  with mp.Pool(int(os.environ.get("WORKERS", 6)), maxtasksperchild=20) as pool:
    R = list(pool.imap_unordered(job, jobs, chunksize=1))
  R.sort(key=lambda x: x["i"])
  banked = json.load(open("docs/artifacts/juliet_headroom.json"))
  read = [x for x in R if x["test"] and not x["trunc0"]]
  fit = [x for x in R if x["fit"]]; fitnt = [x for x in fit if not x["trunc"] and x["space"]]
  out = dict(problems=len(R),
             FW1=dict(vals_equal_all=all(x["vals_equal"] for x in R if not x["trunc"] and not x["trunc0"]),
                      trunc_agree=all(x["trunc"] == x["trunc0"] for x in R), n_trunc=sum(x["trunc"] for x in R),
                      read_n=len(read), read_gold_in=round(sum(x["gold_in"] for x in read) / len(read), 4),
                      banked_n=banked["n_read"], banked_gold_in=banked["gold_in_A"]),
             FW3=dict(fit=len(fit), fit_share=round(len(fit) / len(R), 4), fw3a_miss=sum(not x["fw3a"] for x in fit),
                      fw3b_n=len(fitnt), fw3b_miss=sum(not x["fw3b"] for x in fitnt),
                      fw3c_n=sum("fw3c" in x for x in R), fw3c_miss=sum(not x.get("fw3c", True) for x in R)),
             nsig_median=float(np.median([x["nsig"] for x in R if x["juliet"]])), nsig_max=int(max(x["nsig"] for x in R)),
             nA_median_read=float(np.median([x["nA"] for x in read])))
  out["juliet_problems"] = sum(x["juliet"] for x in R); out["juliet_test"] = sum(x["juliet"] and x["test"] for x in R)
  out["juliet_test_gold_in"] = round(sum(x["gold_in"] for x in R if x["juliet"] and x["test"]) / max(1, out["juliet_test"]), 4)
  print(json.dumps(out, indent=1), flush=True)
  json.dump(dict(summary=out, per=[{k: x[k] for k in ("i", "pkey", "test", "n", "trunc", "juliet", "fit", "nA", "nsig")} for x in R]),
            open("docs/artifacts/prism_juliet.json", "w"))


if __name__ == "__main__":
  main()

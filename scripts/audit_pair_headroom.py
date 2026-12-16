"""Headroom (zero-GPU; the headroom corollary) for the next form: do relations between mentions add over the counted per-mention cache?
Counted round-1 NB (NB-LOCAL's features) + partner features: for every other mention j of the problem, 'pr:<role_j>:<order>:<dist band>'.
  REAL   : role_j = the cache's round-1 argmax for j (subtree of the round-2 cache; leave-one-problem-out on train, full counts on test).
  ORACLE : role_j = j's GOLD round-1 class (the ceiling of relational evidence at this granularity; not buildable).
  STRUCT : partner features without roles: 'pn:<order>:<dist band>' + the number of mentions (does the layout alone help?).
Compared with the base NB (0.4374). Usage: python scripts/audit_pair_headroom.py"""
import os, sys, json, collections
os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
from audit_text_pairs import toks_of, sentences_end
from run_prism_nblocal import mention_feats, NB
rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]; D = np.load(".cache/prism_f1_data.npz"); C1 = int(D["C1"]); SUB = D["SUB"]
tr = [i for i in range(len(rows)) if not D["test"][i]]; te = [i for i in range(len(rows)) if D["test"][i]]
CA = np.load(".cache/prism_f0e_cache.npy")
MF = {i: [mention_feats(r, toks_of(r["text"]), m, sentences_end(r["text"])) for m in range(len(r["values"]))] for i, r in enumerate(rows)}
band = lambda d: "a" if d < 5 else "b" if d < 15 else "c" if d < 40 else "d"
def pos(r, m): return min(r["mentions"][m])
def feats(i, kind):
  r = rows[i]; n = len(r["values"]); out = []
  roles = [int((np.exp(CA[i, m]) @ SUB.T).argmax()) for m in range(n)] if kind == "REAL" else [int(D["r1"][i, m]) for m in range(n)]
  for m in range(n):
    f = collections.Counter(MF[i][m])
    for j in range(n):
      if j == m: continue
      o = "L" if pos(r, j) < pos(r, m) else "R"; b = band(abs(pos(r, j) - pos(r, m)))
      if kind == "STRUCT": f[f"pn:{o}:{b}"] += 1
      else: f[f"pr:{roles[j]}:{o}:{b}"] += 1; f[f"pr:{roles[j]}"] += 1
    if kind == "STRUCT": f[f"n:{n}"] = 1
    out.append(f)
  return out
Ytr = [int(D["r1"][i, m]) for i in tr for m in range(len(rows[i]["values"]))]
Yte = np.array([int(D["r1"][i, m]) for i in te for m in range(len(rows[i]["values"]))])
res = {}
for kind in ("BASE", "STRUCT", "REAL", "ORACLE"):
  F = {i: (MF[i] if kind == "BASE" else feats(i, kind)) for i in tr + te}
  nb = NB([x for i in tr for x in F[i]], Ytr, C1)
  p = np.array([nb.logpost(x).argmax() for i in te for x in F[i]]); ok = p == Yte
  res[kind] = dict(r1=round(float(ok.mean()), 4), big=round(float(ok[Yte == 51].mean()), 3), rare=round(float(ok[Yte != 51].mean()), 3))
print(json.dumps(res, indent=1)); json.dump(res, open("docs/artifacts/prism_pair_headroom.json", "w"))

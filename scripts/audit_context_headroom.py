"""Headroom (zero-GPU): is there per-mention role evidence OUTSIDE the +-6 window? Counted round-1 NB (Laplace 1) with feature sets:
  BASE  : NB-LOCAL (window words, q flag, decade, value)
  W12   : window widened to +-12
  SENT  : BASE + every word of the mention's own sentence ('s:')
  QUES  : BASE + every word of the question (last) sentence ('qw:')
  SQ    : BASE + SENT + QUES
  POS   : BASE + the mention's sentence index from the start / from the question, and its rank among the mentions
Usage: python scripts/audit_context_headroom.py"""
import os, sys, json, collections, re
os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
from audit_text_pairs import toks_of, sentences_end
from run_prism_nblocal import mention_feats, NB
rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]; D = np.load(".cache/prism_f1_data.npz"); C1 = int(D["C1"])
tr = [i for i in range(len(rows)) if not D["test"][i]]; te = [i for i in range(len(rows)) if D["test"][i]]
def sent_ids(toks, text):
  """sentence index of each token from the character offsets (toks_of drops punctuation): count of [.?!] before the token."""
  ends = [k for k, ch in enumerate(text) if ch in ".?!" and (k + 1 == len(text) or text[k + 1] in " \n")]
  return [sum(1 for e in ends if e < t[0]) for t in toks]
def feats(i, kind):
  r = rows[i]; toks = toks_of(r["text"]); last = sentences_end(r["text"]); S = sent_ids(toks, r["text"]); nS = max(S) + 1; out = []
  qs = S[-1] if toks else 0
  order = sorted(range(len(r["values"])), key=lambda m: min(r["mentions"][m]))
  for m in range(len(r["values"])):
    f = collections.Counter(mention_feats(r, toks, m, last)); i0 = min(r["mentions"][m]); s = S[i0]
    if kind == "W12":
      idx = set(r["mentions"][m])
      for t in range(max(0, i0 - 12), min(len(toks), max(idx) + 13)):
        if t not in idx and toks[t][2].isalpha() and not (i0 - 6 <= t <= max(idx) + 6): f["w2:" + toks[t][2]] += 1
    if kind in ("SENT", "SQ"):
      for t, tk in enumerate(toks):
        if S[t] == s and tk[2].isalpha(): f["s:" + tk[2]] += 1
    if kind in ("QUES", "SQ"):
      for t, tk in enumerate(toks):
        if S[t] == qs and tk[2].isalpha(): f["qw:" + tk[2]] += 1
    if kind == "POS":
      f[f"sf:{min(s, 6)}"] = 1; f[f"sq:{min(qs - s, 6)}"] = 1; f[f"rk:{order.index(m)}"] = 1; f[f"rkb:{len(order) - 1 - order.index(m)}"] = 1
    out.append(f)
  return out
Ytr = [int(D["r1"][i, m]) for i in tr for m in range(len(rows[i]["values"]))]
Yte = np.array([int(D["r1"][i, m]) for i in te for m in range(len(rows[i]["values"]))])
if __name__ == "__main__":
  from sklearn.feature_extraction import DictVectorizer
  from sklearn.linear_model import LogisticRegression
  res = {"n_sent_check": None}
  for kind in ("BASE", "W12", "SENT", "QUES", "SQ", "POS"):
    F = {i: feats(i, kind) for i in tr + te}; nb = NB([x for i in tr for x in F[i]], Ytr, C1)
    ok = np.array([nb.logpost(x).argmax() for i in te for x in F[i]]) == Yte
    dv = DictVectorizer(); Xtr = dv.fit_transform([dict(x) for i in tr for x in F[i]]); Xte = dv.transform([dict(x) for i in te for x in F[i]])
    best = None
    for Cr in (0.03, 0.1, 0.3, 1.0):          # C chosen by 5-fold CV over TRAIN problems only
      from sklearn.model_selection import GroupKFold
      g = np.array([i for i in tr for _ in F[i]]); acc = []
      for a, b in GroupKFold(5).split(Xtr, Ytr, g):
        m = LogisticRegression(C=Cr, max_iter=300).fit(Xtr[a], np.array(Ytr)[a]); acc.append((m.predict(Xtr[b]) == np.array(Ytr)[b]).mean())
      if best is None or np.mean(acc) > best[0]: best = (np.mean(acc), Cr)
    lr = LogisticRegression(C=best[1], max_iter=300).fit(Xtr, Ytr); ok2 = lr.predict(Xte) == Yte
    res[kind] = dict(nb=round(float(ok.mean()), 4), lr=round(float(ok2.mean()), 4), lr_C=best[1], lr_big=round(float(ok2[Yte == 51].mean()), 3), lr_rare=round(float(ok2[Yte != 51].mean()), 3))
  r0 = rows[0]; res["n_sent_check"] = max(sent_ids(toks_of(r0["text"]), r0["text"])) + 1
  print(json.dumps(res, indent=1)); json.dump(res, open("docs/artifacts/prism_context_headroom.json", "w"))

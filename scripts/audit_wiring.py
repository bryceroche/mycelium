"""Wiring read (docs/V3_TWO_TREES_WIRING_PREREG.md): leaf pairs and use counts of the printed numbers, from text."""
import os, sys, json, collections, itertools, warnings
warnings.filterwarnings("ignore"); os.environ["STEP_UNITS"] = "concept"
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_motifs import ROWS, tr, te
from audit_steps import norm, isnum
from audit_steps_roles import mention_info


def problem(i):
  r = ROWS[i]; f = r["fnf"]; T = r["toks"]; gv = [x["var"] for x in f if x["ftype"] == "given"]; n = len(gv)
  rel = [x for x in f if x["ftype"] == "rel"]
  leaf = {tuple(sorted((gv.index(x["args"][0]), gv.index(x["args"][1])))) for x in rel
          if all(a in gv for a in x["args"]) and x["args"][0] != x["args"][1]}
  use = [sum(v in x["args"] for x in rel) for v in gv]; M = r["mentions"]; qt = r["q_tok"]
  numpos = [k for k, w in enumerate(T) if isnum(w)]
  units = [mention_info(T, M[k][0])[0] if M[k] else None for k in range(n)]
  pairs = []
  for a, b in itertools.combinations(range(n), 2):
    u, v = min(((u, v) for u in M[a] for v in M[b]), key=lambda uv: abs(uv[0] - uv[1]))
    lo, hi = sorted((u, v)); dist = hi - lo
    t = {f"dist={min(dist, 12) if dist < 12 else (20 if dist < 30 else 40)}": 1, "logdist": float(np.log1p(dist)),
         f"between={min(sum(lo < p < hi for p in numpos), 3)}": 1, f"ngiv={min(n, 5)}": 1,
         "before_q": int(hi < qt), "unit_match": int(units[a] is not None and units[a] == units[b])}
    for w in T[lo + 1:hi][:8]: t[f"B:{norm(w)}"] = 1
    for side, m in (("lo", lo), ("hi", hi)):
      for o in (-2, -1, 1, 2):
        if 0 <= m + o < len(T): t[f"{side}{o}:{norm(T[m + o])}"] = 1
    pairs.append(((a, b), dist, t, int((a, b) in leaf)))
  ranks = np.argsort(np.argsort([d for _, d, _, _ in pairs], kind="stable"), kind="stable")
  for (p, d, t, y), rk in zip(pairs, ranks): t[f"rank={min(int(rk), 3)}"] = 1
  ufeat = []
  for k in range(n):
    t = {f"nment={min(len(M[k]), 3)}": 1, f"ngiv={min(n, 5)}": 1}
    for m in M[k]:
      for o in (-3, -2, -1, 1, 2, 3):
        if 0 <= m + o < len(T): t[f"c{o}:{norm(T[m + o])}"] = 1
    ufeat.append((t, min(use[k], 3)))
  return dict(n=n, pairs=pairs, leaf=leaf, ufeat=ufeat)


if __name__ == "__main__":
  PR = {i: problem(i) for i in tr + te}
  Ptr = [(i, p) for i in tr for p in PR[i]["pairs"]]; Pte = [(i, p) for i in te for p in PR[i]["pairs"]]
  dv = DictVectorizer(); Xtr = dv.fit_transform([p[2] for _, p in Ptr]); Xte = dv.transform([p[2] for _, p in Pte])
  ytr = np.array([p[3] for _, p in Ptr]); yte = np.array([p[3] for _, p in Pte]); gtr = np.array([i for i, _ in Ptr])
  def per_problem(rows, scores):
    by = collections.defaultdict(list)
    for (i, p), s in zip(rows, scores): by[i].append((s, p[0]))
    return by
  def metrics(rows, scores, P, sub):
    by = per_problem(rows, scores); top1, lset = [], []
    for i in P:
      if not sub(PR[i]["n"]) or not PR[i]["leaf"] or i not in by: continue
      o = sorted(by[i], key=lambda x: -x[0]); top1.append(o[0][1] in PR[i]["leaf"])
      k = len(PR[i]["leaf"]); lset.append({p for _, p in o[:k]} == PR[i]["leaf"])
    return dict(TOP1=float(np.mean(top1)), LEAF_SET=float(np.mean(lset)), n=len(top1))
  best = None
  for C in (0.1, 0.3, 1, 3):
    sc = np.zeros(len(ytr))
    for a, b in GroupKFold(5).split(Xtr, ytr, gtr):
      sc[b] = LogisticRegression(C=C, max_iter=3000).fit(Xtr[a], ytr[a]).decision_function(Xtr[b])
    t1 = metrics(Ptr, sc, tr, lambda n: n >= 3)["TOP1"]
    if best is None or t1 > best[1]: best = (C, t1, sc)
  m = LogisticRegression(C=best[0], max_iter=3000).fit(Xtr, ytr); ste = m.decision_function(Xte)
  adj = -np.array([p[1] for _, p in Pte], float)
  out = {"C": best[0], "train_oof_TOP1_ge3": best[1], "AUC_TEXT": float(roc_auc_score(yte, ste)), "AUC_ADJ": float(roc_auc_score(yte, adj))}
  for name, sc in (("TEXT", ste), ("ADJACENT", adj)):
    out[name] = {"ge3": metrics(Pte, sc, te, lambda n: n >= 3), "eq2": metrics(Pte, sc, te, lambda n: n == 2),
                 **{f"n{k}": metrics(Pte, sc, te, lambda n, k=k: n == k) for k in (3, 4, 5)}}
  # use counts
  U = lambda P: [(t, y) for i in P for t, y in PR[i]["ufeat"]]
  Utr, Ute = U(tr), U(te); dvu = DictVectorizer(); A = dvu.fit_transform([t for t, _ in Utr]); B = dvu.transform([t for t, _ in Ute])
  ya = np.array([y for _, y in Utr]); yb = np.array([y for _, y in Ute])
  mu = LogisticRegression(C=0.3, max_iter=3000).fit(A, ya); maj = collections.Counter(ya).most_common(1)[0][0]
  out["USE"] = {"TEXT": float((mu.predict(B) == yb).mean()), "MAJORITY": float((yb == maj).mean()), "dist_test": dict(collections.Counter(yb.tolist()))}
  names = dv.get_feature_names_out(); out["top_pair_feats"] = [names[j] for j in np.argsort(-m.coef_[0])[:25]]
  print("[wr] " + json.dumps(out), flush=True)
  json.dump(out, open("docs/artifacts/two_trees_wiring.json", "w"), indent=1)

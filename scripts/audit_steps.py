"""Step recognition (docs/V3_TWO_TREES_STEPS_PREREG.md): per gold rel step, predict OP (4) and M1 (32) from text read at the step's
given arguments' mentions (+ question words) and the structure prior; oracle wiring."""
import json, collections, sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_motifs import ROWS, tr, te
W = 4
isnum = lambda w: any(ch.isdigit() for ch in w)
norm = lambda w: "#" if isnum(w) else w


def steps(i):
  r = ROWS[i]; f = r["fnf"]; given = {x["var"]: k for k, x in enumerate(x2["var"] for x2 in f if x2["ftype"] == "given")}
  gv = [x["var"] for x in f if x["ftype"] == "given"]; gidx = {v: k for k, v in enumerate(gv)}
  rel = [x for x in f if x["ftype"] == "rel"]; prod = {x["result"]: k for k, x in enumerate(rel)}; T = r["toks"]; q = r["query"]
  depth = {}
  def d(v): return 0 if v in gidx else 1 + max(d(a) for a in rel[prod[v]]["args"]) if v in prod else 0
  out = []
  for k, x in enumerate(rel):
    kinds = ["g" if a in gidx else "d" for a in x["args"]]; res = "q" if x["result"] == q else "i"
    s = {f"S:k={''.join(kinds)}": 1, f"S:r={res}": 1, f"S:kr={''.join(kinds)}{res}": 1, f"S:dep={min(d(x['result']), 6)}": 1}
    t = {}
    for p, a in enumerate(x["args"]):
      if a not in gidx: continue
      for m in r["mentions"][gidx[a]]:
        for o in range(1, W + 1):
          if m - o >= 0: t[f"a{p}L:{norm(T[m - o])}"] = 1; t[f"L:{norm(T[m - o])}"] = 1
          if m + o < len(T): t[f"a{p}R:{norm(T[m + o])}"] = 1; t[f"R:{norm(T[m + o])}"] = 1
    if all(a in gidx for a in x["args"]) and len(x["args"]) == 2 and x["args"][0] != x["args"][1]:
      M0, M1_ = r["mentions"][gidx[x["args"][0]]], r["mentions"][gidx[x["args"][1]]]
      a, b = min(((u, v) for u in M0 for v in M1_), key=lambda uv: abs(uv[0] - uv[1]))
      lo, hi = sorted((a, b))
      for w in T[lo + 1:hi][:8]: t[f"B:{norm(w)}"] = 1
      t[f"B:order={'fwd' if a < b else 'rev'}"] = 1
    for w in T[r["q_tok"]:][:12]: t[f"q:{norm(w)}"] = 1
    m1 = f"{x['op']}({','.join(kinds)})->{res}"
    out.append(dict(struct=s, text=t, op=x["op"], m1=m1, kind="leaf" if kinds == ["g", "g"] else ("pure" if set(kinds) == {"d"} else "mixed")))
  return out


if __name__ == "__main__":
  S = {i: steps(i) for i in tr + te}
  def flat(P): return [(i, s) for i in P for s in S[i]]
  Ftr, Fte = flat(tr), flat(te); grp = np.array([i for i, _ in Ftr])
  out = {"n_steps": {"train": len(Ftr), "test": len(Fte)}, "test_kinds": dict(collections.Counter(s["kind"] for _, s in Fte))}
  print("[st]", json.dumps(out), flush=True)
  for target in ("op", "m1"):
    ytr = np.array([s[target] for _, s in Ftr]); yte = np.array([s[target] for _, s in Fte]); kte = np.array([s["kind"] for _, s in Fte])
    for arm in ("STRUCT", "TEXT+STRUCT"):
      feat = (lambda s: s["struct"]) if arm == "STRUCT" else (lambda s: {**s["struct"], **s["text"]})
      dv = DictVectorizer(); Xtr = dv.fit_transform([feat(s) for _, s in Ftr]); Xte = dv.transform([feat(s) for _, s in Fte])
      best = None
      for C in (0.1, 0.3, 1, 3):
        acc = []
        for a, b in GroupKFold(5).split(Xtr, ytr, grp):
          m = LogisticRegression(C=C, max_iter=3000).fit(Xtr[a], ytr[a]); acc.append((m.predict(Xtr[b]) == ytr[b]).mean())
        if best is None or np.mean(acc) > best[1]: best = (C, float(np.mean(acc)))
      m = LogisticRegression(C=best[0], max_iter=3000).fit(Xtr, ytr); p = m.predict(Xte)
      rec = {"C": best[0], "train_oof": best[1], "test": float((p == yte).mean()),
             **{f"test_{k}": float((p[kte == k] == yte[kte == k]).mean()) for k in ("leaf", "mixed", "pure")}}
      if target == "op" and arm == "TEXT+STRUCT":
        labs = list(m.classes_); rec["confusion"] = {a: dict(collections.Counter(p[yte == a])) for a in labs}
        names = dv.get_feature_names_out(); rec["top_words"] = {c: [names[j] for j in np.argsort(-m.coef_[k])[:15]] for k, c in enumerate(labs)}
      out[f"{target}/{arm}"] = rec
      print(f"[st] {target}/{arm} " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k not in ('confusion', 'top_words')}), flush=True)
  print("[st] confusion", json.dumps(out["op/TEXT+STRUCT"]["confusion"]))
  for c, ws in out["op/TEXT+STRUCT"]["top_words"].items(): print("[st] top", c, " ".join(ws))
  json.dump(out, open("docs/artifacts/two_trees_steps.json", "w"), indent=1)

"""Beam + solver census (docs/V3_TWO_TREES_BEAM_PREREG.md): top-2 op beam per step, exact execution, consistency selection."""
import json, collections, itertools, sys, os, warnings
from fractions import Fraction
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_motifs import ROWS, tr, te
from audit_steps import steps
OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b if b != 0 else None}


def execute(r, ops):
  f = r["fnf"]; val = {x["var"]: Fraction(str(x["value"])) for x in f if x["ftype"] == "given"}
  rel = [x for x in f if x["ftype"] == "rel"]; todo = list(range(len(rel))); ok = True
  while todo:
    prog = False
    for k in list(todo):
      x = rel[k]
      if all(a in val for a in x["args"]):
        a = [val[v] for v in x["args"]]; v = OPS[ops[k]](a[0], a[1]) if len(a) == 2 else None
        if v is None: return None, False
        val[x["result"]] = v; todo.remove(k); prog = True; ok &= v >= 0
    if not prog: return None, False
  ans = val.get(r["query"]); return ans, ok and ans is not None and ans.denominator == 1


def gold(r): return Fraction(str(r["gold"]).replace(",", ""))


if __name__ == "__main__":
  S = {i: steps(i) for i in tr + te}; f = lambda s: {**s["struct"], **s["text"]}
  def probs(fit, ev):
    Ftr = [s for i in fit for s in S[i]]; dv = DictVectorizer(); X = dv.fit_transform([f(s) for s in Ftr])
    m = LogisticRegression(C=0.1, max_iter=3000).fit(X, [s["op"] for s in Ftr]); cl = list(m.classes_)
    return {i: (cl, m.predict_proba(dv.transform([f(s) for s in S[i]]))) for i in ev}
  PT = probs(tr, te); PO = {}
  for a, b in GroupKFold(5).split(tr, groups=tr):
    PO.update(probs([tr[j] for j in a], [tr[j] for j in b]))
  out = {}
  for split, P in (("train_oof", PO), ("test", PT)):
    res = collections.defaultdict(list); ncons = []; bysteps = collections.defaultdict(list)
    for i, (cl, pr) in P.items():
      r = ROWS[i]; g = gold(r); gops = [s["op"] for s in S[i]]
      o, ok = execute(r, gops); res["ORACLE-OPS"].append(o == g)
      top = [np.argsort(-p)[:2] for p in pr]
      beam = sorted(itertools.product(*top), key=lambda a: -sum(np.log(pr[k][j]) for k, j in enumerate(a)))[:512]
      outs = [(execute(r, [cl[j] for j in a])) for a in beam]
      res["READER"].append(outs[0][0] == g)
      cons = [o for o, ok in outs if ok]; ncons.append(len(set(cons)))
      pick = cons[0] if cons else outs[0][0]; res["BEAM+SOLVER"].append(pick == g); bysteps[len(gops)].append(pick == g)
      res["BEAM-ANY"].append(any(o == g for o, _ in outs))
    rec = {k: float(np.mean(v)) for k, v in res.items()}; rec["n"] = len(P)
    rec["consistent_answers"] = {"zero": float(np.mean([c == 0 for c in ncons])), "one": float(np.mean([c == 1 for c in ncons])),
                                 "median": float(np.median(ncons))}
    rec["beam_solver_by_steps"] = {int(k): [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(bysteps.items())}
    out[split] = rec; print(f"[bm] {split} " + json.dumps(rec), flush=True)
  json.dump(out, open("docs/artifacts/two_trees_beam.json", "w"), indent=1)

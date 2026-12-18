"""Second witnesses (docs/V3_TWO_TREES_WITNESS_PREREG.md): CHORD (M1/M2 train counts) and JULIET (frozen F2X colour probs of the
candidate's implied round-2 WL colours) re-rank the consistent beam candidates."""
import os, sys, json, collections, itertools, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
from audit_motifs import ROWS, tr, te, motifs
from audit_steps import steps
from audit_beam import execute, gold
from prism_juliet import wl2
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
assert all(ROWS[i]["r2"] == AF.ROWS[i]["r2"] for i in range(len(ROWS)))
COL = {h: k for k, h in enumerate(AF.D["r2_colors"])}; UNSEEN = len(COL)
GRID = (0, 0.25, 0.5, 1, 2)


def with_ops(r, ops):
  f = [dict(x) for x in r["fnf"]]; k = 0
  for x in f:
    if x["ftype"] == "rel": x["op"] = ops[k]; k += 1
  return f


def colours(r, ops):
  f = with_ops(r, ops); h = wl2(f, r["query"]); gv = [x["var"] for x in f if x["ftype"] == "given"]
  return [COL.get(h[2][("v", v)], UNSEEN) for v in gv]


if __name__ == "__main__":
  # fixture check: gold ops reproduce the fixture colours
  bad = sum(colours(ROWS[i], [x["op"] for x in ROWS[i]["fnf"] if x["ftype"] == "rel"]) != [COL.get(h, UNSEEN) for h in ROWS[i]["r2"]] for i in tr + te)
  print(f"[wt] fixture check: {bad} problems whose gold colours differ", flush=True)
  c1 = collections.Counter(m for i in tr for m in motifs(ROWS[i])[0]); c2 = collections.Counter(m for i in tr for m in motifs(ROWS[i])[1])
  n1, n2 = sum(c1.values()), sum(c2.values())
  def chord(r, ops):
    m1, m2 = motifs({**r, "fnf": with_ops(r, ops)})
    return sum(np.log((c1[m] + 1) / (n1 + 32)) for m in m1) + sum(np.log((c2[m] + 1) / (n2 + 422)) for m in m2)
  S = {i: steps(i) for i in tr + te}; f = lambda s: {**s["struct"], **s["text"]}
  def probs(fit, ev):
    Ftr = [s for i in fit for s in S[i]]; dv = DictVectorizer(); X = dv.fit_transform([f(s) for s in Ftr])
    m = LogisticRegression(C=0.1, max_iter=3000).fit(X, [s["op"] for s in Ftr]); cl = list(m.classes_)
    return {i: (cl, m.predict_proba(dv.transform([f(s) for s in S[i]]))) for i in ev}
  PT = probs(tr, te); PO = {}
  for a, b in GroupKFold(5).split(tr, groups=tr): PO.update(probs([tr[j] for j in a], [tr[j] for j in b]))
  CAND = {}                                                     # i -> list of (reader logp, chord, ops, answer, consistent)
  for P in (PO, PT):
    for i, (cl, pr) in P.items():
      r = ROWS[i]; top = [np.argsort(-p)[:2] for p in pr]
      beam = sorted(itertools.product(*top), key=lambda a: -sum(np.log(pr[k][j]) for k, j in enumerate(a)))[:512]
      L = []
      for a in beam:
        ops = [cl[j] for j in a]; ans, ok = execute(r, ops)
        L.append((sum(np.log(pr[k][j]) for k, j in enumerate(a)), chord(r, ops), ops, ans, ok))
      cons = [x for x in L if x[4]]; CAND[i] = cons if cons else L[:1]
  base = {5: ".cache/PRISM_F2XC_P1024_ps5_probs.npz", 6: ".cache/PRISM_F2X_P1024_ps6_probs.npz"}; out = {}
  rng = np.random.default_rng(0)
  for s in (5, 6):
    Z = np.load(base[s]); Ptr, Pte = Z["oof1"].astype(np.float64), Z["te1"].astype(np.float64)
    def jul(i, ops):
      off, Pm = (AF.OFF_TR, Ptr) if i in AF.OFF_TR else (AF.OFF_TE, Pte)
      if i not in off: return 0.0
      c = colours(ROWS[i], ops); return float(sum(np.log(max(Pm[off[i] + k, c[k]], 1e-9)) for k in range(len(c))))
    J = {i: [jul(i, x[2]) for x in CAND[i]] for i in CAND}
    def acc(P, a, b, vec=False):
      v = np.array([int(CAND[i][int(np.argmax([x[0] + a * x[1] + b * j for x, j in zip(CAND[i], J[i])]))][3] == gold(ROWS[i])) for i in P])
      return v if vec else float(v.mean())
    arms = {"CHORD": [(a, 0) for a in GRID[1:]], "JULIET": [(0, b) for b in GRID[1:]], "BOTH": [(a, b) for a in GRID[1:] for b in GRID[1:]]}
    trv = {g: acc(list(PO), *g) for g in set(sum(arms.values(), [])) | {(0, 0)}}
    rec = {"SOLVER_train": trv[(0, 0)], "SOLVER_test": acc(list(PT), 0, 0)}
    for arm, gs in arms.items():
      g = max(gs, key=lambda g: (trv[g], -g[0] - g[1])); rec[arm] = {"ab": g, "train": trv[g], "test": acc(list(PT), *g)}
    ch = max(arms, key=lambda a: rec[a]["train"]); v1 = acc(list(PT), *rec[ch]["ab"], True); v0 = acc(list(PT), 0, 0, True); d = v1 - v0
    idx = rng.integers(0, len(d), (2000, len(d)))
    jset = [i for i in PT if i in AF.OFF_TE]
    rec["chosen"] = ch; rec["d"] = float(d.mean()); rec["d_se"] = float(d[idx].mean(1).std())
    rec["juliet_set"] = {"n": len(jset), "SOLVER": acc(jset, 0, 0), "chosen": acc(jset, *rec[ch]["ab"])}
    out[f"ps{s}"] = rec; print(f"[wt] ps{s} " + json.dumps(rec), flush=True)
  json.dump(out, open("docs/artifacts/two_trees_witness.json", "w"), indent=1)

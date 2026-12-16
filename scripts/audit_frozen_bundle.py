"""Zero-GPU (CPU) encoding test: can FROZEN random word phases, bundled, carry what a linear model on word counts carries? Features per
mention = complex bundles of frozen unit phasors (P dims), each lane RMS-normalised, concatenated as [Re, Im]:
  WIN  : window words (+-6, NB-LOCAL's word features) + the non-word features (q flag, decade, exact value) as frozen phases
  SENT : WIN + a lane of the mention's own sentence words
Logistic regression (C chosen by 5-fold CV over train problems) on the bundles vs on the raw counts (audit_context_headroom).
Usage: python scripts/audit_frozen_bundle.py"""
import os, sys, json, collections, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
from audit_context_headroom import feats, rows, D, tr, te, Ytr, Yte
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
FW = {i: feats(i, "BASE") for i in tr + te}; FS = {i: feats(i, "SENT") for i in tr + te}
res = {}
for P in tuple(int(x) for x in os.environ.get("FB_P", "256,1024").split(",")):
  g = np.random.default_rng(20261215); ph = {}
  def code(k):
    if k not in ph: ph[k] = np.exp(1j * g.uniform(-np.pi, np.pi, P))
    return ph[k]
  def lane(x, pred):
    v = np.zeros(P, complex)
    for k, n in x.items():
      if pred(k): v += n * code(k)
    r = np.sqrt((np.abs(v) ** 2).mean()); return v / r if r > 0 else v
  for kind in ("WIN", "SENT"):
    def enc(i, m):
      x = FW[i][m]; L = [lane(x, lambda k: k.startswith("w:")), lane(x, lambda k: not k.startswith("w:"))]
      if kind == "SENT": L.append(lane(FS[i][m], lambda k: k.startswith("s:")))
      z = np.concatenate(L); return np.concatenate([z.real, z.imag])
    Xtr = np.stack([enc(i, m) for i in tr for m in range(len(FW[i]))]); Xte = np.stack([enc(i, m) for i in te for m in range(len(FW[i]))])
    grp = np.array([i for i in tr for _ in FW[i]]); y = np.array(Ytr); best = None
    for Cr in tuple(float(x) for x in os.environ.get("FB_C", "0.01,0.03,0.1,0.3").split(",")):
      acc = [(LogisticRegression(C=Cr, max_iter=400).fit(Xtr[a], y[a]).predict(Xtr[b]) == y[b]).mean() for a, b in GroupKFold(5).split(Xtr, y, grp)]
      if best is None or np.mean(acc) > best[0]: best = (np.mean(acc), Cr)
    ok = LogisticRegression(C=best[1], max_iter=400).fit(Xtr, y).predict(Xte) == Yte
    res[f"{kind}_P{P}"] = dict(r1=round(float(ok.mean()), 4), C=best[1], big=round(float(ok[Yte == 51].mean()), 3), rare=round(float(ok[Yte != 51].mean()), 3))
    print(f"{kind}_P{P}", res[f"{kind}_P{P}"], flush=True)
json.dump(res, open(f"docs/artifacts/prism_frozen_bundle_{os.environ.get('FB_P', 'all').replace(',', '_')}.json", "w"))

"""F0fW-A (GPU, the run's own settings): P=1024, full train split, phase seed 1 (already read; no test labels used here), C=0.001.
The converged tinygrad fit vs sklearn's LogisticRegression optimum: train objective gap <= 0.005 and train-prediction agreement
>= 0.98. Also reports steps used."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f0f as F
from sklearn.linear_model import LogisticRegression
Xtr, ytr, grp, Xte, yte = F.features(1, 1024); C = 0.001; ncls = int(max(ytr.max(), yte.max())) + 1
t = time.time(); W, b, lo = F.fit(Xtr, ytr, C, ncls); tg = time.time() - t
sk = LogisticRegression(C=C, max_iter=1000).fit(Xtr, ytr)
def obj(lg, Wn):
  m = lg.max(-1, keepdims=True); lse = np.log(np.exp(lg - m).sum(-1)) + m[:, 0]
  return float((lse - lg[np.arange(len(ytr)), ytr]).mean() + (Wn ** 2).sum() / (2 * C * len(ytr)))
Wsk = np.zeros_like(W); Wsk[:, sk.classes_] = sk.coef_.T; bsk = np.full(ncls, -1e9, np.float32); bsk[sk.classes_] = sk.intercept_
o_tg, o_sk = obj(Xtr @ W + b, W), obj(Xtr @ Wsk + bsk, Wsk[:, sk.classes_])
agree = float((F.predict((W, b), Xtr) == sk.predict(Xtr)).mean())
res = dict(obj_tinygrad=o_tg, obj_sklearn=o_sk, train_agree=agree, fit_seconds=round(tg, 1), PASS=bool(o_tg <= o_sk + 0.005 and agree >= 0.98))
print(json.dumps(res)); json.dump(res, open("docs/artifacts/prism_f0f_witness_a.json", "w"))

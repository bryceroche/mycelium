"""F0fW (CPU): the tinygrad full-batch fit equals sklearn's LogisticRegression optimum on a subset (same objective): test-prediction
agreement >= 0.97 and |objective gap| small; features are deterministic given the phase seed."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ["DEV"] = "CPU"
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f0f as F
from sklearn.linear_model import LogisticRegression
Xtr, ytr, grp, Xte, yte = F.features(7, 128)
Xtr2, *_ = F.features(7, 128)
sub = np.arange(3000); C = 0.01; ncls = int(max(ytr.max(), yte.max())) + 1
W, b, lo = F.fit(Xtr[sub], ytr[sub], C, ncls, steps=1500)
sk = LogisticRegression(C=C, max_iter=2000).fit(Xtr[sub], ytr[sub])
agree = float((F.predict((W, b), Xte) == sk.predict(Xte)).mean())
def obj(lg, y, Wn): 
  m = lg.max(-1, keepdims=True); lse = np.log(np.exp(lg - m).sum(-1)) + m[:, 0]
  return float((lse - lg[np.arange(len(y)), y]).mean() + (Wn ** 2).sum() / (2 * C * len(y)))
Wsk = np.zeros_like(W); Wsk[:, sk.classes_] = sk.coef_.T; bsk = np.full(ncls, -1e9); bsk[sk.classes_] = sk.intercept_
o_tg = obj(Xtr[sub] @ W + b, ytr[sub], W); o_sk = obj(Xtr[sub] @ Wsk + bsk, ytr[sub], Wsk[:, sk.classes_])
res = dict(agree=agree, obj_tinygrad=o_tg, obj_sklearn=o_sk, deterministic=bool(np.array_equal(Xtr, Xtr2)),
           acc_tinygrad=float((F.predict((W, b), Xte) == yte).mean()), acc_sklearn=float((sk.predict(Xte) == yte).mean()))
res["PASS"] = res["agree"] >= 0.97 and o_tg <= o_sk + 0.01 and res["deterministic"]
print(json.dumps(res)); json.dump(res, open("docs/artifacts/prism_f0f_witness.json", "w"))

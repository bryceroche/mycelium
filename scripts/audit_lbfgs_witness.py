"""W1-L (GPU, the W1 run's own settings: P=1024, C=0.001, phase seed 3, pass-1 design = the three lanes + the zero notebook lane,
train only; test rows are used only for prediction agreement, never labels). The batched L-BFGS fitter (scripts/prism_lbfgs.py)
fits the 5 GroupKFold folds + the full train set (sequential L-BFGS). References: sklearn's LogisticRegression optimum (lbfgs, tol 1e-8)
on fold 0 and on the full set; the banked Adam fold-0 objective (prism_w1_warm_witness.json, 1.57748).
PASS (all): (1) fold-0 and full objectives <= sklearn's + 0.002; (2) prediction agreement with sklearn >= 0.98 (fold 0 on its
held-out fold; full on the test rows); (3) WARM: a second batch warm-started from the full optimum (every fold) reaches each
fold's cold objective within 0.002 (the runner warm-starts across passes)."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f0f as F, run_prism_w1 as W1
from prism_lbfgs import fit_batch
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
C = 0.001; K = W1.C1
Xtr, ytr, grp, Xte, yte = F.features(3, 1024)
Xtr = np.concatenate([Xtr, np.zeros((len(Xtr), 2048), np.float32)], 1); Xte = np.concatenate([Xte, np.zeros((len(Xte), 2048), np.float32)], 1)
folds = list(GroupKFold(5).split(Xtr, ytr, grp)); rows = [a for a, _ in folds] + [np.arange(len(Xtr))]
def obj(r, W, b):
  lg = Xtr[r] @ W + b; m = lg.max(-1, keepdims=True); lse = np.log(np.exp(lg - m).sum(-1)) + m[:, 0]
  return float((lse - lg[np.arange(len(r)), ytr[r]]).mean() + (W.astype(np.float64) ** 2).sum() / (2 * C * len(r)))
Ws, bs, f, it, ev, sec = fit_batch(Xtr, ytr, rows, C, K)
print(f"[wl] cold batch: {sec:.1f}s iters {it.tolist()} evals {ev}", flush=True)
Ww, bw, fw, itw, evw, secw = fit_batch(Xtr, ytr, rows, C, K, W0=[Ws[5]] * 6, b0=[bs[5]] * 6)
print(f"[wl] warm batch: {secw:.1f}s iters {itw.tolist()} evals {evw}", flush=True)
res = dict(cold_sec=round(sec, 1), cold_iters=it.tolist(), cold_evals=ev, warm_sec=round(secw, 1), warm_iters=itw.tolist(),
           obj_lbfgs=[obj(rows[g], Ws[g], bs[g]) for g in range(6)], obj_warm=[obj(rows[g], Ww[g], bw[g]) for g in range(6)],
           adam_fold0_banked=1.5774778127670288)
for g, name, held in ((0, "fold0", (Xtr[folds[0][1]])), (5, "full", Xte)):
  t = time.time(); r = rows[g]; sk = LogisticRegression(C=C, max_iter=3000, tol=1e-8).fit(Xtr[r], ytr[r])
  Wk = np.zeros((Xtr.shape[1], K), np.float32); bk = np.full(K, -1e4, np.float32); Wk[:, sk.classes_] = sk.coef_.T; bk[sk.classes_] = sk.intercept_
  res[f"obj_sklearn_{name}"] = obj(r, Wk, bk); res[f"sklearn_sec_{name}"] = round(time.time() - t)
  res[f"agree_{name}"] = float(((held @ Ws[g] + bs[g]).argmax(-1) == (held @ Wk + bk).argmax(-1)).mean())
  print(f"[wl] {name}: lbfgs {res['obj_lbfgs'][g]:.6f} sklearn {res[f'obj_sklearn_{name}']:.6f} agree {res[f'agree_{name}']:.4f}", flush=True)
res["PASS"] = bool(res["obj_lbfgs"][0] <= res["obj_sklearn_fold0"] + 0.002 and res["obj_lbfgs"][5] <= res["obj_sklearn_full"] + 0.002
                   and res["agree_fold0"] >= 0.98 and res["agree_full"] >= 0.98
                   and all(abs(res["obj_warm"][g] - res["obj_lbfgs"][g]) <= 0.002 for g in range(6)))
print(json.dumps(res)); json.dump(res, open("docs/artifacts/prism_lbfgs_witness.json", "w"))

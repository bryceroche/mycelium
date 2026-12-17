"""Descriptive (after the parts-head verdict): which of the 26 relational parts read from the local lanes? Full-train count heads
(seed 5, C=0.001), per part: AUC of P(count > 0) overall and on tail mentions (threshold-free); majority-count baseline, test accuracy, recall of NONZERO counts overall and on tail (< 100) mentions."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_parts_head as H, run_prism_f0f as F
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
AF, C2, CNT, K = H.AF, H.C2, H.CNT, H.K
PNAMES = [p for p in sorted(H.T.PIDX, key=H.T.PIDX.get) if p[0] != "own"]
Xtr, ytr, grp, Xte, _ = F.features(5, 1024)
Y_TR, Y_TE = AF.Y_TR, AF.Y_TE; m = Y_TE < C2
YP_TR = CNT[np.minimum(Y_TR, C2 - 1)]; YP_TE = CNT[np.minimum(Y_TE, C2 - 1)]
cnt = np.bincount(Y_TR[Y_TR < C2], minlength=C2 + 1); tail = (cnt[Y_TE] < 100) & m
L = Parallel(n_jobs=8, backend="threading")(delayed(lambda k: H.fit_part(Xtr, YP_TR[:, k], [Xte])[0])(k) for k in range(K))
rows = []
for k in range(K):
  pr = L[k].argmax(1); y = YP_TE[:, k]; maj = np.bincount(YP_TR[:, k]).argmax(); nz = (y > 0) & m
  rows.append(dict(part=f"{PNAMES[k][0]}:{PNAMES[k][1][:6]}", train_nonzero=int((YP_TR[:, k] > 0).sum()), maj_acc=float((y[m] == maj).mean()),
                   acc=float((pr[m] == y[m]).mean()), nz_recall=float((pr[nz] == y[nz]).mean()) if nz.any() else None,
                   nz_recall_tail=float((pr[nz & tail] == y[nz & tail]).mean()) if (nz & tail).any() else None, n_nz_tail=int((nz & tail).sum()),
                   auc=float(roc_auc_score(y[m] > 0, 1 - np.exp(L[k][m, 0]))) if 0 < nz.sum() < m.sum() else None,
                   auc_tail=float(roc_auc_score(y[tail] > 0, 1 - np.exp(L[k][tail, 0]))) if 0 < (nz & tail).sum() < tail.sum() else None))
rows.sort(key=lambda r: -r["train_nonzero"])
for r in rows: print(json.dumps(r, default=lambda x: round(x, 3)))
allok = np.all(np.stack([L[k].argmax(1) == YP_TE[:, k] for k in range(K)], 1), 1)
print(json.dumps(dict(all_parts_right_all=float(allok[m].mean()), all_parts_right_tail=float(allok[tail].mean()), tail_n=int(tail.sum()))))
json.dump(dict(parts=rows, all_parts_right_all=float(allok[m].mean()), all_parts_right_tail=float(allok[tail].mean())), open("docs/artifacts/prism_parts_map.json", "w"), indent=1)

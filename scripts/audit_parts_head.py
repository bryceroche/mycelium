"""Parts head (docs/V3_PRISM_PARTS_HEAD_PREREG.md; zero-GPU; sklearn as instrument). Per relational contract part k, a multinomial
head over the mention's COUNT of k; leaf score s(c) = sum_k log p_k(count_k(c)); fused with the F2 linear head (dump, pass 1)."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_two_trees as T
import run_prism_f0f as F
from audit_context_headroom import tr, te
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed
AF, C2, NC = T.AF, T.C2, T.NC
SEEDS = [int(s) for s in os.environ.get("PH_SEEDS", "5,6").split(",")]; BETAS = (0, 0.25, 0.5, 1, 2)
OWN = np.array([p[0] == "own" for p in sorted(T.PIDX, key=T.PIDX.get)])
CNT = T.LP[:, ~OWN].astype(int)                                          # (282, 26) leaf -> part counts
assert len({tuple(r) for r in CNT}) == C2, "leaves must be identified by their part counts"
K = CNT.shape[1]


def fit_part(X, y, Xs):
  """multinomial over counts; returns log-prob tables for each X in Xs over count values 0..CNT.max()."""
  vals = np.unique(y); out = []
  if len(vals) == 1:
    for Z in Xs: L = np.full((len(Z), CNT.max() + 1), np.log(1e-9)); L[:, vals[0]] = 0.0; out.append(L)
    return out
  lr = LogisticRegression(C=0.001, max_iter=1000).fit(X, y)
  for Z in Xs:
    L = np.full((len(Z), CNT.max() + 1), np.log(1e-9)); L[:, lr.classes_] = np.log(np.maximum(lr.predict_proba(Z), 1e-9)); out.append(L)
  return out


def leaf_scores(LPs):
  """LPs: list over parts of (n, maxcount+1) log-probs -> (n, NC) leaf log-scores (the unseen bucket gets -inf-ish)."""
  S = np.zeros((LPs[0].shape[0], NC)); S[:, C2] = -1e9
  for k in range(K): S[:, :C2] += LPs[k][:, CNT[:, k]]
  return S


def softmax(L):
  L = L - L.max(1, keepdims=True); P = np.exp(L); return P / P.sum(1, keepdims=True)


if __name__ == "__main__":
  Y_TR, Y_TE = AF.Y_TR, AF.Y_TE; out = {}
  cnt = np.bincount(Y_TR[Y_TR < C2], minlength=NC); cte = cnt[Y_TE]
  BANDS = {"lt30": cte < 30, "30_100": (cte >= 30) & (cte < 100), "lt100": cte < 100, "ge100": cte >= 100}
  tailp = [i for i in te if AF.JS.get(i) is not None and (cnt[AF.D["r2"][i, :len(AF.ROWS[i]["values"])]] < 100).any()]
  YP_TR = CNT[np.minimum(Y_TR, C2 - 1)]; YP_TE = np.where((Y_TE < C2)[:, None], CNT[np.minimum(Y_TE, C2 - 1)], -1)
  for s in SEEDS:
    Xtr, ytr, grp, Xte, _ = F.features(s, 1024); folds = list(GroupKFold(5).split(Xtr, ytr, grp))
    Z = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz"); Ltr, Lte = Z["oof1"].astype(np.float64), Z["te1"].astype(np.float64)
    jobs = [(k, f) for k in range(K) for f in range(6)]
    def run(k, f):
      if f < 5: a, b_ = folds[f]; return fit_part(Xtr[a], YP_TR[a, k], [Xtr[b_]])[0]
      return fit_part(Xtr, YP_TR[:, k], [Xte])[0]
    R = Parallel(n_jobs=8, backend="threading")(delayed(run)(k, f) for k, f in jobs); RR = dict(zip(jobs, R))
    OOFk = []
    for k in range(K):
      M = np.zeros((len(Xtr), CNT.max() + 1))
      for f, (a, b_) in enumerate(folds): M[b_] = RR[(k, f)]
      OOFk.append(M)
    TEk = [RR[(k, 5)] for k in range(K)]
    Str, Ste = leaf_scores(OOFk), leaf_scores(TEk)
    part_acc = {k: float((TEk[k].argmax(1) == YP_TE[:, k])[YP_TE[:, k] >= 0].mean()) for k in range(K)}
    lLtr, lLte = np.log(Ltr + 1e-12), np.log(Lte + 1e-12)
    beta = max(BETAS, key=lambda b: ((softmax(lLtr + b * Str).argmax(1) == Y_TR).mean(), -b))
    arms = {"LR": Lte, "PARTS": softmax(Ste), "FUSED": softmax(lLte + beta * Ste)}; res = dict(beta=beta, part_acc=part_acc)
    for nm, P in arms.items():
      ok = P.argmax(1) == Y_TE
      res[nm] = dict(fine=float(ok.mean()), **{b: float(ok[m].mean()) for b, m in BANDS.items()},
                     coarse=float(((P @ AF.SUB.T).argmax(-1) == AF.R1_TE).mean()), ANS=AF.ans_read(te, AF.OFF_TE, P)["ANS"],
                     ANS_tail=AF.ans_read(tailp, AF.OFF_TE, P)["ANS"])
      print(f"[ph] ps{s} {nm} " + json.dumps({k: round(v, 4) for k, v in res[nm].items()}), flush=True)
    print(f"[ph] ps{s} beta {beta} | FUSED-LR: lt100 {res['FUSED']['lt100'] - res['LR']['lt100']:+.4f} fine {res['FUSED']['fine'] - res['LR']['fine']:+.4f} "
          f"ANS {res['FUSED']['ANS'] - res['LR']['ANS']:+.4f} | part acc median {np.median(list(part_acc.values())):.3f}", flush=True)
    out[f"ps{s}"] = res
  json.dump(out, open("docs/artifacts/prism_parts_head.json", "w"), indent=1)

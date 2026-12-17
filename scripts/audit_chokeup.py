"""Choke-up read (docs/V3_PRISM_CHOKEUP_PREREG.md): TEXT vs TEXT + short-swing pair features (unit match, adjacent cues, +-2 shared
words), into Juliet's pair bits over the F2 pass-1 leaves. Reuses the resonance read's units, folds and Juliet scoring."""
import os, sys, json, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_resonance as RZ
import run_prism_f0f as F
from audit_context_headroom import tr, te
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score
AF, ROWS, PU, Y, is_tr = RZ.AF, RZ.ROWS, RZ.PU, RZ.Y, RZ.is_tr
CUES = {"each", "per", "every", "times", "twice", "half", "left", "more", "less", "total", "cost", "costs", "of", "for", "than"}


def short(i, a, b):
  t = ROWS[i]["toks"]; xa, xb = min(ROWS[i]["mentions"][a]), min(ROWS[i]["mentions"][b])
  if xb < xa: xa, xb = xb, xa
  unit = lambda x: next((t[k] for k in range(x + 1, min(len(t), x + 4)) if t[k].isalpha()), None)
  win = lambda x: {t[k] for k in range(max(0, x - 2), min(len(t), x + 3)) if k != x and t[k].isalpha()}
  f = collections.Counter(); ua, ub = unit(xa), unit(xb); f["um:" + str(int(ua is not None and ua == ub))] = 1
  wa, wb = win(xa), win(xb)
  for w in wa & CUES: f["cA:" + w] = 1
  for w in wb & CUES: f["cB:" + w] = 1
  f["sh:" + str(min(len(wa & wb), 2))] = 1
  return dict(f)


if __name__ == "__main__":
  pidx = collections.defaultdict(list)
  for k, u in enumerate(PU): pidx[u[0]].append(k)
  DU = DictVectorizer(); U = [short(u[0], u[1], u[2]) for u in PU]
  XU = DU.fit([x for x, t in zip(U, is_tr) if t]).transform(U).tocsr()
  arms = {"TEXT": RZ.XT_all, "CHOKE": sp.hstack([RZ.XT_all, XU]).tocsr()}
  trk, tek = np.where(is_tr)[0], np.where(~is_tr)[0]; out = {}
  for s in RZ.SEEDS:
    Xtr, ytr, grp, _, _ = F.features(s, RZ.P); folds = list(GroupKFold(5).split(Xtr, ytr, grp)); fold_of = {}
    for f, (_, b_) in enumerate(folds):
      for g in set(grp[b_]): fold_of[g] = f
    pf = np.array([fold_of.get(u[0], -1) for u in PU])
    Z = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz"); Ltr, Lte = Z["oof1"].astype(np.float64), Z["te1"].astype(np.float64)
    res = {"reader_ANS": AF.ans_read(te, AF.OFF_TE, Lte)["ANS"]}
    for name, X in arms.items():
      Q = {}
      for C in RZ.CS:
        q = np.zeros(len(PU))
        for f in range(5):
          a = trk[pf[trk] != f]; b_ = trk[pf[trk] == f]; q[b_] = LogisticRegression(C=C, max_iter=3000).fit(X[a], Y[a]).predict_proba(X[b_])[:, 1]
        Q[C] = q
      cb = max(RZ.CS, key=lambda C: (roc_auc_score(Y[trk], Q[C][trk]), -C)); q = Q[cb].copy()
      q[tek] = LogisticRegression(C=cb, max_iter=3000).fit(X[trk], Y[trk]).predict_proba(X[tek])[:, 1]
      qf = lambda i: q[pidx[i]]
      gtr = {g: RZ.juliet_ans(tr, AF.OFF_TR, Ltr, qf, g) for g in RZ.GAMMAS}; g = max(RZ.GAMMAS, key=lambda x: (gtr[x], -x))
      res[name] = dict(C=cb, auc_oof=float(roc_auc_score(Y[trk], q[trk])), auc_test=float(roc_auc_score(Y[tek], q[tek])), gamma=g,
                       train_ANS={str(k): round(v, 4) for k, v in gtr.items()}, ANS=RZ.juliet_ans(te, AF.OFF_TE, Lte, qf, g))
      print(f"[cu] ps{s} {name} " + json.dumps(res[name], default=lambda x: round(x, 4)), flush=True)
    win = max(arms, key=lambda a: (res[a]["train_ANS"][str(res[a]["gamma"])], a == "TEXT")); res["train_chosen"] = win
    print(f"[cu] ps{s} reader {res['reader_ANS']:.4f} | chosen {win}: ANS {res[win]['ANS']:.4f} ({res[win]['ANS'] - res['reader_ANS']:+.4f}) | "
          f"AUC TEXT {res['TEXT']['auc_test']:.4f} CHOKE {res['CHOKE']['auc_test']:.4f}", flush=True)
    out[f"ps{s}"] = res
  json.dump(out, open("docs/artifacts/prism_chokeup.json", "w"), indent=1)

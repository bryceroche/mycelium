"""Knots read (docs/V3_PRISM_KNOTS_PREREG.md; zero-GPU; sklearn as the instrument). BASE (the F2 reader's keys) vs + OVER-UNDER
(side-tagged window words, exact +-1/+-2 tokens) vs + CROSSING (bridge words to the nearest number on each side, bridge key,
neighbour decade, unit match); fine head, C by train out-of-fold ANS, Juliet reads the probabilities."""
import os, sys, json, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
from audit_context_headroom import feats, tr, te
from audit_text_pairs import toks_of
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from joblib import Parallel, delayed
ROWS, NC = AF.ROWS, AF.NC; CS = (0.03, 0.1, 0.3, 1.0)
isnum = lambda w: w[0].isdigit()


def knot_feats(i):
  r = ROWS[i]; toks = toks_of(r["text"]); W = [t[2] for t in toks]; nums = [k for k, w in enumerate(W) if isnum(w)]; ou, cr = [], []
  unit = lambda x: next((W[k] for k in range(x + 1, min(len(W), x + 4)) if W[k].isalpha()), None)
  for m in range(len(r["values"])):
    idx = set(r["mentions"][m]); a, c = collections.Counter(), collections.Counter()
    for x in sorted(idx):
      for t in range(max(0, x - 6), min(len(W), x + 7)):
        if t not in idx and W[t].isalpha(): a[("wl:" if t < x else "wr:") + W[t]] += 1
      for o in (-2, -1, 1, 2):
        if 0 <= x + o < len(W): a[f"p{o:+d}:" + ("#" if isnum(W[x + o]) else W[x + o])] += 1
      for side, nb in (("l", max((k for k in nums if k < x and k not in idx), default=None)),
                       ("r", min((k for k in nums if k > x and k not in idx), default=None))):
        if nb is None: c[f"x{side}:none"] += 1; continue
        lo, hi = (nb, x) if nb < x else (x, nb); br = W[lo + 1:hi]
        if len(br) > 6: c[f"x{side}:far"] += 1
        else:
          for w in br: c[f"x{side}:" + w] += 1
          if len(br) <= 3: c[f"x{side}b:" + "_".join(br)] += 1
        c[f"x{side}d:{len(W[nb].replace(',', '').split('.')[0]) - 1}"] += 1
        ux, un = unit(x), unit(nb); c[f"um:{side.upper()}:{int(ux is not None and ux == un)}"] += 1
    ou.append(a); cr.append(c)
  return ou, cr


def full(lr, X):
  P = np.full((X.shape[0], NC), 1e-9); P[:, lr.classes_] = lr.predict_proba(X); return P / P.sum(-1, keepdims=True)


if __name__ == "__main__":
  B = {i: feats(i, "SENT") for i in list(tr) + list(te)}; K = {i: knot_feats(i) for i in list(tr) + list(te)}
  arm_dicts = {"BASE": lambda i, m: B[i][m], "OVER-UNDER": lambda i, m: {**B[i][m], **K[i][0][m]},
               "CROSSING": lambda i, m: {**B[i][m], **K[i][0][m], **K[i][1][m]}}
  grp = np.array([i for i in tr for _ in ROWS[i]["values"]]); folds = list(GroupKFold(5).split(grp, grp, grp))
  cnt = np.bincount(AF.Y_TR, minlength=NC); cte = cnt[AF.Y_TE]
  BANDS = {"lt30": cte < 30, "30_100": (cte >= 30) & (cte < 100), "ge100": cte >= 100}
  tailp = [i for i in te if AF.JS.get(i) is not None and (cnt[AF.D["r2"][i, :len(ROWS[i]["values"])]] < 100).any()]
  out = {}; PTE = {}
  for name, fd in arm_dicts.items():
    dv = DictVectorizer(); Xtr = dv.fit_transform([fd(i, m) for i in tr for m in range(len(ROWS[i]["values"]))])
    Xte = dv.transform([fd(i, m) for i in te for m in range(len(ROWS[i]["values"]))])
    def oof(C):
      P = np.zeros((Xtr.shape[0], NC))
      for a, b_ in folds: P[b_] = full(LogisticRegression(C=C, max_iter=1000).fit(Xtr[a], AF.Y_TR[a]), Xtr[b_])
      return AF.ans_read(tr, AF.OFF_TR, P)["ANS"]
    gtr = dict(zip(CS, Parallel(n_jobs=4, backend="loky")(delayed(oof)(C) for C in CS))); C = max(CS, key=lambda c: (gtr[c], -c))
    P = full(LogisticRegression(C=C, max_iter=1000).fit(Xtr, AF.Y_TR), Xte); PTE[name] = P; ok = P.argmax(-1) == AF.Y_TE
    out[name] = dict(n_feats=Xtr.shape[1], C=C, train_ANS={str(k): round(v, 4) for k, v in gtr.items()}, ANS=AF.ans_read(te, AF.OFF_TE, P)["ANS"],
                     ANS_tail=AF.ans_read(tailp, AF.OFF_TE, P)["ANS"], fine=float(ok.mean()), **{b: float(ok[m].mean()) for b, m in BANDS.items()})
    print(f"[kn] {name} " + json.dumps(out[name], default=lambda x: round(x, 4)), flush=True)
  # paired bootstrap of ANS differences over test problems
  def per_problem(P):
    v = []
    for i in te:
      if AF.JS.get(i) is None: continue
      R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(P[AF.OFF_TE[i]:AF.OFF_TE[i] + n], 1e-9))
      v.append(int(str(vals[lp[np.arange(n)[None, :], R].sum(-1).argmax()]) == ROWS[i]["gold"]))
    return np.array(v)
  pp = {k: per_problem(P) for k, P in PTE.items()}; rng = np.random.default_rng(0); idx = rng.integers(0, len(pp["BASE"]), (2000, len(pp["BASE"])))
  for k in ("OVER-UNDER", "CROSSING"):
    d = pp[k] - pp["BASE"]; out[k]["dANS"] = float(d.mean()); out[k]["dANS_se"] = float(d[idx].mean(1).std())
  win = max(("OVER-UNDER", "CROSSING"), key=lambda k: (out[k]["train_ANS"][str(out[k]["C"])], k == "OVER-UNDER")); out["train_chosen"] = win
  print(f"[kn] BASE {out['BASE']['ANS']:.4f} | OVER-UNDER {out['OVER-UNDER']['dANS']:+.4f} (se {out['OVER-UNDER']['dANS_se']:.4f}) | "
        f"CROSSING {out['CROSSING']['dANS']:+.4f} (se {out['CROSSING']['dANS_se']:.4f}) | chosen {win}", flush=True)
  json.dump(out, open("docs/artifacts/prism_knots.json", "w"), indent=1)

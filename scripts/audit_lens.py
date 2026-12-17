"""Lens read (docs/V3_PRISM_LENS_PREREG.md): CROSSING (the knots arm, re-run) vs LENS (side x log-distance rings over the own
sentence, exact +-2 tokens, the crossing on rings with no far cut-off); the knots instrument unchanged."""
import os, sys, json, re, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
import prism_knots as PK
from audit_knots import full, CS
from audit_context_headroom import feats, tr, te
from audit_text_pairs import toks_of
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from joblib import Parallel, delayed
ROWS, NC = AF.ROWS, AF.NC; ring = lambda d: min(int(np.log2(d)), 4)


def lens_feats(r):
  toks = toks_of(r["text"]); W = [t[2] for t in toks]; nums = [k for k, w in enumerate(W) if PK.isnum(w)]
  ends = [k for k, ch in enumerate(r["text"]) if ch in ".?!" and (k + 1 == len(r["text"]) or r["text"][k + 1] in " \n")]
  S = [sum(1 for e in ends if e < t[0]) for t in toks]; out = []
  unit = lambda x: next((W[k] for k in range(x + 1, min(len(W), x + 4)) if W[k].isalpha()), None)
  for m in range(len(r["values"])):
    idx = set(r["mentions"][m]); c = collections.Counter()
    for x in sorted(idx):
      for t in range(len(W)):
        if S[t] == S[x] and t not in idx and W[t].isalpha(): c[f"{'l' if t < x else 'r'}{ring(abs(t - x))}:" + W[t]] += 1
      for o in (-2, -1, 1, 2):
        if 0 <= x + o < len(W): c[f"p{o:+d}:" + ("#" if PK.isnum(W[x + o]) else W[x + o])] += 1
      for side, nb in (("l", max((k for k in nums if k < x and k not in idx), default=None)),
                       ("r", min((k for k in nums if k > x and k not in idx), default=None))):
        if nb is None: c[f"x{side}:none"] += 1; continue
        lo, hi = (nb, x) if nb < x else (x, nb); br = list(range(lo + 1, hi))
        for t in br: c[f"x{side}{ring(abs(t - x))}:" + W[t]] += 1
        if len(br) <= 3: c[f"x{side}b:" + "_".join(W[t] for t in br)] += 1
        c[f"x{side}n:{ring(len(br) + 1)}"] += 1
        c[f"x{side}d:{len(W[nb].replace(',', '').split('.')[0]) - 1}"] += 1
        ux, un = unit(x), unit(nb); c[f"um:{side.upper()}:{int(ux is not None and ux == un)}"] += 1
    out.append(c)
  return out


if __name__ == "__main__":
  B = {i: feats(i, "SENT") for i in list(tr) + list(te)}; K = {i: PK.knot_feats(ROWS[i]) for i in list(tr) + list(te)}
  L = {i: lens_feats(ROWS[i]) for i in list(tr) + list(te)}
  arm_dicts = {"CROSSING": lambda i, m: {**B[i][m], **K[i][0][m], **K[i][1][m]}, "LENS": lambda i, m: {**B[i][m], **L[i][m]}}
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
    print(f"[ln] {name} " + json.dumps(out[name], default=lambda x: round(x, 4)), flush=True)
    if name == "CROSSING": assert abs(out[name]["ANS"] - 0.1692) <= 0.002, "CROSSING does not reproduce the banked knots arm"
  def per_problem(P):
    v = []
    for i in te:
      if AF.JS.get(i) is None: continue
      R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(P[AF.OFF_TE[i]:AF.OFF_TE[i] + n], 1e-9))
      v.append(int(str(vals[lp[np.arange(n)[None, :], R].sum(-1).argmax()]) == ROWS[i]["gold"]))
    return np.array(v)
  d = per_problem(PTE["LENS"]) - per_problem(PTE["CROSSING"]); idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
  out["LENS"]["dANS"] = float(d.mean()); out["LENS"]["dANS_se"] = float(d[idx].mean(1).std())
  print(f"[ln] CROSSING {out['CROSSING']['ANS']:.4f} | LENS {out['LENS']['dANS']:+.4f} (se {out['LENS']['dANS_se']:.4f})", flush=True)
  json.dump(out, open("docs/artifacts/prism_lens.json", "w"), indent=1)

"""Key reader (docs/V3_PRISM_KEYS_PREREG.md, Amendment A): whole-problem text -> p(which round-1 classes sound) and p(how many);
Juliet adds the key's log-probability to each state's score over F2X pass 1. sklearn as the instrument."""
import os, sys, json, itertools, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
import prism_knots as PK
from audit_context_headroom import tr, te, sent_ids
from audit_text_pairs import toks_of
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score, log_loss
from joblib import Parallel, delayed
ROWS, PAR, D = AF.ROWS, AF.PAR, AF.D; C1 = int(D["C1"]); CS = (0.03, 0.1, 0.3, 1.0)
GS, GZ = (0, 0.25, 0.5, 1, 2), (0, 0.5, 1, 2)


def pfeats(i):
  r = ROWS[i]; toks = toks_of(r["text"]); S = sent_ids(toks, r["text"]); f = collections.Counter(); qs = S[-1] if toks else 0
  for t, tk in enumerate(toks):
    if tk[2].isalpha(): f["a:" + tk[2]] += 1; f["q:" + tk[2]] += int(S[t] == qs)
  f["n:" + str(len(r["values"]))] = 1
  for c in PK.knot_feats(r)[1]:
    for k, v in c.items(): f["m:" + k] += v
  return {k: v for k, v in f.items() if v}


nm = lambda i: len(ROWS[i]["values"])
SET = {i: set(PAR[D["r2"][i, :nm(i)]].tolist()) for i in list(tr) + list(te)}
YS = np.array([[c in SET[i] for c in range(C1)] for i in tr], int); YZ = np.array([min(len(SET[i]), 5) - 1 for i in tr])


def oof_fit(X, Xte, y, C, folds, kind):
  def one(f):
    a = folds[f][0] if f < 5 else np.arange(X.shape[0])
    if len(set(y[a])) < 2: return ("const", y[a][0])
    return ("lr", LogisticRegression(C=C, max_iter=2000).fit(X[a], y[a]))
  ms = [one(f) for f in range(6)]; K = 2 if kind == "bin" else 5
  def pr(m, Z):
    if m[0] == "const": P = np.full((Z.shape[0], K), 1e-4); P[:, m[1]] = 1; return P / P.sum(1, keepdims=True)
    P = np.full((Z.shape[0], K), 1e-4); P[:, m[1].classes_] = m[1].predict_proba(Z); return P / P.sum(1, keepdims=True)
  O = np.zeros((X.shape[0], K))
  for f, (_, b_) in enumerate(folds): O[b_] = pr(ms[f], X[b_])
  return O, pr(ms[5], Xte)


def score(split, off, P, PS, PZ, gs, gz, idx_of, vec=False):
  v = []
  for i in split:
    if AF.JS.get(i) is None: continue
    R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(P[off[i]:off[i] + n], 1e-9))
    s = lp[np.arange(n)[None, :], R].sum(-1); j = idx_of[i]
    if gs or gz:
      pr = PAR[R]; mem = np.zeros((len(R), C1), bool); mem[np.repeat(np.arange(len(R)), n), pr.ravel()] = True
      ls, l1 = np.log(np.maximum(PS[j], 1e-6)), np.log(np.maximum(1 - PS[j], 1e-6))
      s = s + gs * (mem * ls + (~mem) * l1).sum(-1) + gz * np.log(np.maximum(PZ[j][np.minimum(mem.sum(-1), 5) - 1], 1e-6))
    v.append(int(str(vals[s.argmax()]) == ROWS[i]["gold"]))
  v = np.array(v); return v if vec else float(v.mean())


if __name__ == "__main__":
  dv = DictVectorizer(); Xtr = dv.fit_transform([pfeats(i) for i in tr]); Xte = dv.transform([pfeats(i) for i in te])
  mgrp = np.array([i for i in tr for _ in ROWS[i]["values"]])            # the reader's folds, mapped to problems
  fold_of = {}
  for f, (_, b_) in enumerate(GroupKFold(5).split(mgrp, mgrp, mgrp)):
    for g in set(mgrp[b_]): fold_of[g] = f
  pf = np.array([fold_of[i] for i in tr]); folds = [(np.where(pf != f)[0], np.where(pf == f)[0]) for f in range(5)]
  itr = {i: k for k, i in enumerate(tr)}; ite = {i: k for k, i in enumerate(te)}
  YSte = np.array([[c in SET[i] for c in range(C1)] for i in te], int)
  # KEY-SET heads: C by OOF log-loss over all classes
  best = None
  for C in CS:
    R = Parallel(n_jobs=4, backend="threading")(delayed(oof_fit)(Xtr, Xte, YS[:, c], C, folds, "bin") for c in range(C1))
    O = np.stack([r[0][:, 1] for r in R], 1); T = np.stack([r[1][:, 1] for r in R], 1)
    ll = float(np.mean([log_loss(YS[:, c], O[:, c], labels=[0, 1]) for c in range(C1)]))
    print(f"[kr] SET C {C}: OOF logloss {ll:.4f}", flush=True)
    if best is None or ll < best[0]: best = (ll, C, O, T)
  _, Cs_, PS_tr, PS_te = best
  pres = [c for c in range(C1) if 0 < YSte[:, c].sum() < len(te)]
  auc = float(np.mean([roc_auc_score(YSte[:, c], PS_te[:, c]) for c in pres]))
  bz = None
  for C in CS:
    O, T = oof_fit(Xtr, Xte, YZ, C, folds, "multi"); ll = log_loss(YZ, O, labels=range(5))
    print(f"[kr] SIZE C {C}: OOF logloss {ll:.4f}", flush=True)
    if bz is None or ll < bz[0]: bz = (ll, C, O, T)
  _, Cz_, PZ_tr, PZ_te = bz
  YZte = np.array([min(len(SET[i]), 5) - 1 for i in te]); zacc = float((PZ_te.argmax(1) == YZte).mean())
  out = dict(C_set=Cs_, C_size=Cz_, set_auc=auc, size_acc=zacc, size_majority=float(np.bincount(YZte).max() / len(YZte)))
  print(f"[kr] heads: SET C {Cs_} mean AUC {auc:.4f} | SIZE C {Cz_} acc {zacc:.4f} (majority {out['size_majority']:.4f})", flush=True)
  for s in (5, 6):
    Z = np.load(f".cache/PRISM_F2X_P1024_ps{s}_probs.npz"); Ptr, Pte = Z["oof1"].astype(np.float64), Z["te1"].astype(np.float64)
    gtr = {g: score(tr, AF.OFF_TR, Ptr, PS_tr, PZ_tr, *g, itr) for g in itertools.product(GS, GZ)}
    pick = lambda cands: max(cands, key=lambda g: (gtr[g], -sum(g)))
    arms = {"BOTH": pick(list(gtr)), "SET": pick([g for g in gtr if g[1] == 0]), "SIZE": pick([g for g in gtr if g[0] == 0])}
    base = score(te, AF.OFF_TE, Pte, PS_te, PZ_te, 0, 0, ite, True); rec = dict(base=float(base.mean()))
    rng = np.random.default_rng(0); idx = rng.integers(0, len(base), (2000, len(base)))
    for a, g in arms.items():
      v = score(te, AF.OFF_TE, Pte, PS_te, PZ_te, *g, ite, True); d = v - base
      rec[a] = dict(g=list(g), train=gtr[g], train0=gtr[(0, 0)], ANS=float(v.mean()), d=float(d.mean()), d_se=float(d[idx].mean(1).std()))
      print(f"[kr] ps{s} {a} g {g}: train OOF {gtr[g]:.4f} (vs {gtr[(0, 0)]:.4f}) | test {v.mean():.4f} vs {base.mean():.4f} ({d.mean():+.4f}, se {d[idx].mean(1).std():.4f})", flush=True)
    out[f"ps{s}"] = rec
  json.dump(out, open("docs/artifacts/prism_key_reader.json", "w"), indent=1)

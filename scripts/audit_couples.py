"""Couples read (docs/V3_PRISM_COUPLES_PREREG.md; zero-GPU; sklearn as the instrument). Band couples (WIN / SENT / ORDER / CROSS)
and level couples (COARSE / FINE, the U-Net) play map -> shuffle -> reduce; shuffle rules ECHO / CROSS / TURBO; vs the JOINT reader."""
import os, sys, json, itertools, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
import prism_knots as PK
from audit_knots import CS
from audit_context_headroom import feats, tr, te
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from joblib import Parallel, delayed
ROWS, NC, PAR = AF.ROWS, AF.NC, AF.PAR; C1 = int(AF.D["C1"]); NJ = 4                       # 4 workers: each 283-class L-BFGS fit holds ~1.6 GB (an OOM at 10 workers, 12-17)
KC = {"fine": NC, "coarse": C1}
Y = {"fine": (AF.Y_TR, AF.Y_TE), "coarse": (PAR[AF.Y_TR], PAR[AF.Y_TE])}
grp = np.array([i for i in tr for _ in ROWS[i]["values"]]); FOLDS = list(GroupKFold(5).split(grp, grp, grp))


def full(lr, X, K):
  P = np.full((X.shape[0], K), 1e-9); P[:, lr.classes_] = lr.predict_proba(X); return P / P.sum(-1, keepdims=True)


def fitpred(Xtr, Xte, level, C):
  """-> OOF train probs, test probs, the 5 fold models + the full model."""
  ytr, K = Y[level][0], KC[level]
  def one(f):
    a = FOLDS[f][0] if f < 5 else np.arange(Xtr.shape[0]); return LogisticRegression(C=C, max_iter=1000).fit(Xtr[a], ytr[a])
  ms = Parallel(n_jobs=NJ, backend="loky")(delayed(one)(f) for f in range(6))
  O = np.zeros((Xtr.shape[0], K))
  for f, (_, b_) in enumerate(FOLDS): O[b_] = full(ms[f], Xtr[b_], K)
  return O, full(ms[5], Xte, K), ms


def predict(ms, Xtr, Xte, K):
  O = np.zeros((Xtr.shape[0], K))
  for f, (_, b_) in enumerate(FOLDS): O[b_] = full(ms[f], Xtr[b_], K)
  return O, full(ms[5], Xte, K)


def states(i, level):
  R, vals = AF.JS[i]; return (R if level == "fine" else PAR[R]), vals


def marg(split, off, P, level):
  """Juliet's vote marginal per mention from one couple's probabilities (zeros where Juliet has no states)."""
  M = np.zeros_like(P)
  for i in split:
    if AF.JS.get(i) is None: continue
    R, _ = states(i, level); n = R.shape[1]; lp = np.log(np.maximum(P[off[i]:off[i] + n], 1e-9))
    s = lp[np.arange(n)[None, :], R].sum(-1); w = np.exp(s - s.max()); w /= w.sum()
    M[off[i]:off[i] + n] = np.stack([np.bincount(R[:, m], weights=w, minlength=P.shape[1]) for m in range(n)])
  return M


def reduce_ans(split, off, Ps, per_problem=False):
  """Ps: list of (P, level). Juliet scores states by the sum of every couple's log p."""
  v = []
  for i in split:
    if AF.JS.get(i) is None: continue
    s = 0
    for P, level in Ps:
      R, vals = states(i, level); n = R.shape[1]; lp = np.log(np.maximum(P[off[i]:off[i] + n], 1e-9))
      s = s + lp[np.arange(n)[None, :], R].sum(-1)
    v.append(int(str(vals[s.argmax()]) == ROWS[i]["gold"]))
  v = np.array(v); return v if per_problem else float(v.mean())


def margins(split, off, P, level):
  out = []
  for i in split:
    if AF.JS.get(i) is None: continue
    R, vals = states(i, level); n = R.shape[1]; lp = np.log(np.maximum(P[off[i]:off[i] + n], 1e-9))
    s = lp[np.arange(n)[None, :], R].sum(-1); g = np.array([str(v) == ROWS[i]["gold"] for v in vals])
    out.append(s[g].max() - s[~g].max() if g.any() and (~g).any() else np.nan)
  return np.array(out)


def with_msgs(X, blocks):
  return sp.hstack([X] + [sp.csr_matrix(b) for b in blocks]).tocsr() if blocks else X


def play(couples, log):
  """couples: {name: (Xtr, Xte, level)}. Returns arm -> (train OOF ANS, test ANS, per-problem test vector), round-1 probs."""
  arms = {}; P1 = {}; Cs = {}
  for nm, (Xtr, Xte, level) in couples.items():                                     # MAP: round 1, C by OOF ANS of its own Juliet
    best = None
    for C in CS:
      O, T, ms = fitpred(Xtr, Xte, level, C); a = reduce_ans(tr, AF.OFF_TR, [(O, level)])
      if best is None or a > best[0]: best = (a, C, O, T)
    Cs[nm] = best[1]; P1[nm] = (best[2], best[3]); log(f"  map {nm}: C {best[1]} own OOF ANS {best[0]:.4f} test {reduce_ans(te, AF.OFF_TE, [(best[3], level)]):.4f}")
  lv = {nm: c[2] for nm, c in couples.items()}
  def score(P):                                                                      # REDUCE over a dict name -> (OOF, test)
    return (reduce_ans(tr, AF.OFF_TR, [(P[n][0], lv[n]) for n in P]), reduce_ans(te, AF.OFF_TE, [(P[n][1], lv[n]) for n in P]),
            reduce_ans(te, AF.OFF_TE, [(P[n][1], lv[n]) for n in P], True))
  arms["REDUCE"] = score(P1)
  M1 = {n: (marg(tr, AF.OFF_TR, P1[n][0], lv[n]), marg(te, AF.OFF_TE, P1[n][1], lv[n])) for n in couples}
  P2 = {}; MS2 = {}
  for rule in ("ECHO", "CROSS"):                                                     # SHUFFLE: round 2
    P = {}
    for b, (Xtr, Xte, level) in couples.items():
      src = [c for c in couples if rule == "ECHO" or c != b]
      O, T, ms = fitpred(with_msgs(Xtr, [M1[c][0] for c in src]), with_msgs(Xte, [M1[c][1] for c in src]), level, Cs[b])
      P[b] = (O, T)
      if rule == "CROSS": MS2[b] = (ms, src)
    arms[rule] = score(P); P2[rule] = P
  M2 = {n: (marg(tr, AF.OFF_TR, P2["CROSS"][n][0], lv[n]), marg(te, AF.OFF_TE, P2["CROSS"][n][1], lv[n])) for n in couples}
  def turbo_msg(c, b):                                                               # what c says beyond what b told it
    ms, src = MS2[c]; Xtr, Xte, level = couples[c]
    bt = [np.zeros_like(M1[s][0]) if s == b else M1[s][0] for s in src]; be = [np.zeros_like(M1[s][1]) if s == b else M1[s][1] for s in src]
    O, T = predict(ms, with_msgs(Xtr, bt), with_msgs(Xte, be), KC[level])
    return marg(tr, AF.OFF_TR, O, level), marg(te, AF.OFF_TE, T, level)
  for rule in ("CROSS-3", "TURBO"):                                                  # round 3 at equal depth
    P = {}
    for b, (Xtr, Xte, level) in couples.items():
      msg = [M2[c] if rule == "CROSS-3" else turbo_msg(c, b) for c in couples if c != b]
      O, T, _ = fitpred(with_msgs(Xtr, [m[0] for m in msg]), with_msgs(Xte, [m[1] for m in msg]), level, Cs[b]); P[b] = (O, T)
    arms[rule] = score(P)
  for a, v in arms.items(): log(f"  {a}: train OOF {v[0]:.4f} test {v[1]:.4f}")
  return arms, P1, Cs


if __name__ == "__main__":
  logf = open("docs/artifacts/prism_couples.log", "w")
  def log(s): print("[cp] " + s, flush=True); logf.write(s + "\n"); logf.flush()
  B = {i: feats(i, "SENT") for i in list(tr) + list(te)}; K = {i: PK.knot_feats(ROWS[i]) for i in list(tr) + list(te)}
  keyfns = {"WIN": lambda i, m: {k: v for k, v in B[i][m].items() if not k.startswith("s:")},
            "SENT": lambda i, m: {k: v for k, v in B[i][m].items() if k.startswith("s:")},
            "ORDER": lambda i, m: dict(K[i][0][m]), "CROSS": lambda i, m: dict(K[i][1][m])}
  allk = lambda i, m: {**B[i][m], **K[i][0][m], **K[i][1][m]}
  def mats(fd):
    dv = DictVectorizer(); Xtr = dv.fit_transform([fd(i, m) for i in tr for m in range(len(ROWS[i]["values"]))])
    return Xtr, dv.transform([fd(i, m) for i in te for m in range(len(ROWS[i]["values"]))])
  XJ = mats(allk); out = {}
  # JOINT and JOINT-ECHO (the reference and the current weave's self write-back)
  log("JOINT"); jb = None
  for C in CS:
    O, T, _ = fitpred(*XJ, "fine", C); a = reduce_ans(tr, AF.OFF_TR, [(O, "fine")])
    if jb is None or a > jb[0]: jb = (a, C, O, T)
  joint_te = reduce_ans(te, AF.OFF_TE, [(jb[3], "fine")]); assert abs(joint_te - 0.1692) <= 0.002, f"JOINT {joint_te} != banked 0.1692"
  jv = reduce_ans(te, AF.OFF_TE, [(jb[3], "fine")], True); log(f"  JOINT: C {jb[1]} train OOF {jb[0]:.4f} test {joint_te:.4f}")
  Mj = (marg(tr, AF.OFF_TR, jb[2], "fine"), marg(te, AF.OFF_TE, jb[3], "fine"))
  O, T, _ = fitpred(with_msgs(XJ[0], [Mj[0]]), with_msgs(XJ[1], [Mj[1]]), "fine", jb[1])
  out["JOINT"] = dict(C=jb[1], train=jb[0], test=joint_te)
  out["JOINT-ECHO"] = dict(train=reduce_ans(tr, AF.OFF_TR, [(O, "fine")]), test=reduce_ans(te, AF.OFF_TE, [(T, "fine")]))
  log(f"  JOINT-ECHO: train OOF {out['JOINT-ECHO']['train']:.4f} test {out['JOINT-ECHO']['test']:.4f}")
  fam = {}
  log("BAND couples")
  fam["band"] = play({n: (*mats(f), "fine") for n, f in keyfns.items()}, log)
  log("LEVEL couples (U-Net)")
  fam["level"] = play({"COARSE": (*XJ, "coarse"), "FINE": (*XJ, "fine")}, log)
  # gold-margin overlap between band couples at round 1
  P1 = fam["band"][1]; Mg = {n: margins(te, AF.OFF_TE, P1[n][1], "fine") for n in P1}; ok = ~np.isnan(Mg["WIN"])
  out["band_margin_spearman"] = {f"{a}~{b}": round(float(spearmanr(Mg[a][ok], Mg[b][ok])[0]), 3) for a, b in itertools.combinations(Mg, 2)}
  log("  band margin Spearman " + json.dumps(out["band_margin_spearman"]))
  cand = [(f, a) for f in fam for a in fam[f][0]]; ch = max(cand, key=lambda fa: fam[fa[0]][0][fa[1]][0])
  rng = np.random.default_rng(0)
  for f in fam:
    out[f] = {"C": fam[f][2]}
    for a, (trn, tst, vec) in fam[f][0].items():
      d = vec - jv; idx = rng.integers(0, len(d), (2000, len(d)))
      out[f][a] = dict(train=trn, test=tst, d_vs_joint=float(d.mean()), d_se=float(d[idx].mean(1).std()))
  out["chosen"] = list(ch); c = out[ch[0]][ch[1]]
  log(f"CHOSEN {ch[0]}/{ch[1]} (train OOF {c['train']:.4f}): test {c['test']:.4f} vs JOINT {joint_te:.4f} -> {c['d_vs_joint']:+.4f} (se {c['d_se']:.4f})")
  json.dump(out, open("docs/artifacts/prism_couples.json", "w"), indent=1)

"""Resonance read (docs/V3_PRISM_RESONANCE_PREREG.md; zero-GPU; sklearn as instrument). Pair model 'the two givens share a step' from
TEXT pair features, + scalar per-lane resonance (RES-S), + the bound product z_A * conj(z_B) (RES-B); then Juliet's state score adds
gamma * sum_pairs log-lik of the state's pair bits under q, over the F2 pass-1 fine leaves."""
import os, sys, json, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
import run_prism_f0f as F
from audit_context_headroom import tr, te
from audit_text_pairs import toks_of, pair_feats, sentences_end
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed
ROWS, D, NC = AF.ROWS, AF.D, AF.NC
SEEDS = [int(s) for s in os.environ.get("RS_SEEDS", "5,6").split(",")]; CS = (0.001, 0.01, 0.1); GAMMAS = (0, 0.25, 0.5, 1, 2); P = 1024

# pair units, problem order = tr then te (the mention order of the features)
PU = []                                                   # (problem, a, b, label, text feats)
for i in list(tr) + list(te):
  r = ROWS[i]; toks = toks_of(r["text"]); last = sentences_end(r["text"])
  for a, b, y in r["pairs"]:
    f = pair_feats(r["text"], toks, r["mentions"][a], r["mentions"][b], r["values"][a], r["values"][b], last) or collections.Counter()
    f["val:" + r["values"][a]] += 1; f["val:" + r["values"][b]] += 1; PU.append((i, a, b, int(y), dict(f)))
TRS = set(tr); is_tr = np.array([u[0] in TRS for u in PU]); Y = np.array([u[3] for u in PU])
DV = DictVectorizer(); XT_all = DV.fit([u[4] for u, t in zip(PU, is_tr) if t]).transform([u[4] for u in PU]).tocsr()
first = lambda i, m: min(ROWS[i]["mentions"][m])


def juliet_ans(split, off, Pm, q_of, gamma):
  """ANS with the pair term; q_of(i) -> per-pair q (len = #pairs of problem i) or None."""
  ok = nb = 0
  for i in split:
    if AF.JS.get(i) is None: continue
    R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(Pm[off[i]:off[i] + n], 1e-9))
    s = lp[np.arange(n)[None, :], R].sum(-1)
    if gamma > 0:
      q = np.clip(q_of(i), 1e-4, 1 - 1e-4); z = np.load(f".cache/prism_f1_juliet/{int(i)}.npz")
      bits = (z["sig_pairs"][:, None] >> np.arange(len(q))[None, :]) & 1
      s = s + gamma * (bits * np.log(q) + (1 - bits) * np.log(1 - q)).sum(-1)
    ok += int(str(vals[s.argmax()]) == ROWS[i]["gold"]); nb += 1
  return ok / nb


if __name__ == "__main__":
  out = {}
  # pair index per problem (rows' pair order = Juliet's bit order)
  pidx = collections.defaultdict(list)
  for k, u in enumerate(PU): pidx[u[0]].append(k)
  for s in SEEDS:
    Xtr, ytr, grp, Xte, _ = F.features(s, P); folds = list(GroupKFold(5).split(Xtr, ytr, grp))
    fold_of = {}
    for f, (_, b_) in enumerate(folds):
      for g in set(grp[b_]): fold_of[g] = f
    Zc = {}; j = 0
    for i in tr: n = len(ROWS[i]["values"]); Zc[i] = Xtr[j:j + n, :3 * P] + 1j * Xtr[j:j + n, 3 * P:]; j += n
    j = 0
    for i in te: n = len(ROWS[i]["values"]); Zc[i] = Xte[j:j + n, :3 * P] + 1j * Xte[j:j + n, 3 * P:]; j += n
    BP = np.zeros((len(PU), 6 * P), np.float32); RS = np.zeros((len(PU), 3), np.float32)
    for k, (i, a, b, _, _) in enumerate(PU):
      if first(i, b) < first(i, a): a, b = b, a
      z = Zc[i][a] * np.conj(Zc[i][b]); BP[k] = np.concatenate([z.real, z.imag]); RS[k] = [z[l * P:(l + 1) * P].real.mean() for l in range(3)]
    arms = {"TEXT": XT_all, "RES-S": sp.hstack([XT_all, sp.csr_matrix(RS)]).tocsr(), "RES-B": sp.hstack([XT_all, sp.csr_matrix(RS), sp.csr_matrix(BP)]).tocsr()}
    pf = np.array([fold_of.get(u[0], -1) for u in PU]); trk = np.where(is_tr)[0]; tek = np.where(~is_tr)[0]
    Z = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz"); Ltr, Lte = Z["oof1"].astype(np.float64), Z["te1"].astype(np.float64)
    res = {"reader_ANS": AF.ans_read(te, AF.OFF_TE, Lte)["ANS"]}
    for name, X in arms.items():
      def oof_c(C):
        q = np.zeros(len(PU))
        for f in range(5):
          a = trk[pf[trk] != f]; b_ = trk[pf[trk] == f]
          q[b_] = LogisticRegression(C=C, max_iter=2000).fit(X[a], Y[a]).predict_proba(X[b_])[:, 1]
        return q
      Q = dict(zip(CS, Parallel(n_jobs=3, backend="threading")(delayed(oof_c)(C) for C in CS)))
      cbest = max(CS, key=lambda C: (roc_auc_score(Y[trk], Q[C][trk]), -C)); q = Q[cbest].copy()
      q[tek] = LogisticRegression(C=cbest, max_iter=2000).fit(X[trk], Y[trk]).predict_proba(X[tek])[:, 1]
      qf = lambda i: q[pidx[i]]
      gtr = {g: juliet_ans(tr, AF.OFF_TR, Ltr, qf, g) for g in GAMMAS}; g = max(GAMMAS, key=lambda x: (gtr[x], -x))
      res[name] = dict(C=cbest, auc_oof=float(roc_auc_score(Y[trk], q[trk])), auc_test=float(roc_auc_score(Y[tek], q[tek])),
                       gamma=g, train_ANS={str(k): round(v, 4) for k, v in gtr.items()}, ANS=juliet_ans(te, AF.OFF_TE, Lte, qf, g))
      print(f"[rs] ps{s} {name} " + json.dumps(res[name], default=lambda x: round(x, 4)), flush=True)
    qo = lambda i: np.where(Y[pidx[i]] == 1, 0.999, 0.001)
    res["ORACLE"] = {str(g): juliet_ans(te, AF.OFF_TE, Lte, qo, g) for g in GAMMAS[1:]}
    win = max(arms, key=lambda a: (res[a]["train_ANS"][str(res[a]["gamma"])], a == "TEXT")); res["train_chosen"] = win
    print(f"[rs] ps{s} reader {res['reader_ANS']:.4f} | chosen {win}: ANS {res[win]['ANS']:.4f} ({res[win]['ANS'] - res['reader_ANS']:+.4f}) | "
          f"AUC TEXT {res['TEXT']['auc_test']:.4f} RES-S {res['RES-S']['auc_test']:.4f} RES-B {res['RES-B']['auc_test']:.4f} | ORACLE {json.dumps(res['ORACLE'])}", flush=True)
    out[f"ps{s}"] = res
  json.dump(out, open("docs/artifacts/prism_resonance.json", "w"), indent=1)

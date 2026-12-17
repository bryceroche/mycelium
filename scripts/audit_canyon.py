"""Canyon census (docs/V3_PRISM_GLARE_CANYON_PREREG.md, part 2): READER / PARTS / PAIRS / PRIOR each score Juliet's states alone
(train out-of-fold, test full-fit); gold-margin overlap between signals; the fixed-weight stack's test ceiling (a deliberate peek)."""
import os, sys, json, itertools, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_parts_head as H
import audit_resonance as RZ
import audit_glare as G
import run_prism_f0f as F
from audit_context_headroom import tr, te
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed
AF, ROWS, NC = RZ.AF, RZ.ROWS, RZ.NC; PU, Y, is_tr = RZ.PU, RZ.Y, RZ.is_tr
SIG = ("READER", "PARTS", "PAIRS", "PRIOR")
GRID = list(itertools.product((0, 0.25, 0.5, 1), (0, 0.25, 0.5, 1, 2), (0, 0.25, 0.5, 1)))


def state_scores(split, off, logp_of, q_of):
  """per problem: dict signal -> (S,) state score; plus gold mask over states."""
  out = {}
  for i in split:
    if AF.JS.get(i) is None: continue
    R, vals = AF.JS[i]; n = R.shape[1]; ar = np.arange(n)[None, :]; d = {}
    for nm, L in logp_of.items(): d[nm] = L[off[i]:off[i] + n][ar, R].sum(-1)
    q = np.clip(q_of(i), 1e-4, 1 - 1e-4); z = np.load(f".cache/prism_f1_juliet/{int(i)}.npz")
    bits = (z["sig_pairs"][:, None] >> np.arange(len(q))[None, :]) & 1
    d["PAIRS"] = (bits * np.log(q) + (1 - bits) * np.log(1 - q)).sum(-1)
    out[i] = (d, np.array([str(v) == ROWS[i]["gold"] for v in vals]))
  return out


def ans(SS, w):
  ok = 0
  for d, g in SS.values(): s = sum(w[k] * d[k] for k in w if w[k]); ok += int(g[s.argmax()])
  return ok / len(SS)


def margins(SS, k):
  return np.array([(d[k][g].max() - d[k][~g].max()) if g.any() and (~g).any() else np.nan for d, g in SS.values()])


if __name__ == "__main__":
  pidx = collections.defaultdict(list)
  for k, u in enumerate(PU): pidx[u[0]].append(k)
  out = {}; trk, tek = np.where(is_tr)[0], np.where(~is_tr)[0]
  YP_TR = H.CNT[np.minimum(AF.Y_TR, H.C2 - 1)]
  for s in (5, 6):
    Xtr, ytr, grp, Xte, _ = F.features(s, 1024); folds = list(GroupKFold(5).split(Xtr, ytr, grp))
    # PARTS (the parts head, same folds and C as its prereg)
    jobs = [(k, f) for k in range(H.K) for f in range(6)]
    def run(k, f):
      if f < 5: a, b_ = folds[f]; return H.fit_part(Xtr[a], YP_TR[a, k], [Xtr[b_]])[0]
      return H.fit_part(Xtr, YP_TR[:, k], [Xte])[0]
    RR = dict(zip(jobs, Parallel(n_jobs=8, backend="threading")(delayed(run)(k, f) for k, f in jobs)))
    OOFk = []
    for k in range(H.K):
      M = np.zeros((len(Xtr), H.CNT.max() + 1))
      for f, (a, b_) in enumerate(folds): M[b_] = RR[(k, f)]
      OOFk.append(M)
    Ptr_parts, Pte_parts = H.softmax(H.leaf_scores(OOFk)), H.softmax(H.leaf_scores([RR[(k, 5)] for k in range(H.K)]))
    # PAIRS (TEXT pair model, C = 0.1 as banked by OOF AUC)
    fold_of = {}
    for f, (_, b_) in enumerate(folds):
      for g in set(grp[b_]): fold_of[g] = f
    pf = np.array([fold_of.get(u[0], -1) for u in PU]); q = np.zeros(len(PU)); X = RZ.XT_all
    for f in range(5):
      a = trk[pf[trk] != f]; b_ = trk[pf[trk] == f]; q[b_] = LogisticRegression(C=0.1, max_iter=3000).fit(X[a], Y[a]).predict_proba(X[b_])[:, 1]
    q[tek] = LogisticRegression(C=0.1, max_iter=3000).fit(X[trk], Y[trk]).predict_proba(X[tek])[:, 1]
    qf = lambda i: q[pidx[i]]
    Z = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz")
    lg = lambda P: np.log(np.maximum(P, 1e-9))
    SStr = state_scores(tr, AF.OFF_TR, {"READER": lg(Z["oof1"].astype(np.float64)), "PARTS": lg(Ptr_parts),
                                         "PRIOR": np.broadcast_to(G.LOGPI, (len(AF.Y_TR), NC))}, qf)
    SSte = state_scores(te, AF.OFF_TE, {"READER": lg(Z["te1"].astype(np.float64)), "PARTS": lg(Pte_parts),
                                         "PRIOR": np.broadcast_to(G.LOGPI, (len(AF.Y_TE), NC))}, qf)
    one = {k: ans(SSte, {k: 1}) for k in SIG}
    right = {k: np.array([g[d[k].argmax()] for d, g in SSte.values()]) for k in SIG}
    M = {k: margins(SSte, k) for k in SIG}; ok = ~np.isnan(M["READER"])
    corr = {f"{a}~{b}": round(float(spearmanr(M[a][ok], M[b][ok])[0]), 3) for a, b in itertools.combinations(SIG, 2)}
    comp = {k: int((right[k] & ~right["READER"]).sum()) for k in SIG if k != "READER"}
    union = float(np.any(np.stack(list(right.values())), 0).mean())
    wf = lambda wp, wq, b: {"READER": 1, "PARTS": wp, "PAIRS": wq, "PRIOR": -b}
    gte = {g: ans(SSte, wf(*g)) for g in GRID}; gtr = {g: ans(SStr, wf(*g)) for g in GRID}
    best = max(GRID, key=lambda g: (gte[g], -sum(g))); chosen = max(GRID, key=lambda g: (gtr[g], -sum(g)))
    res = dict(standalone=one, margin_spearman=corr, complementary_vs_reader=comp, union=union, n=len(SSte), n_gold_present=int(ok.sum()),
               reader=gte[(0, 0, 0)], ceiling=gte[best], ceiling_at=best, chosen_at=chosen, chosen_train=gtr[chosen], chosen_test=gte[chosen])
    print(f"[cn] ps{s} " + json.dumps(res, default=lambda x: round(x, 4) if isinstance(x, float) else str(x)), flush=True)
    print(f"[cn] ps{s} ceiling {gte[best] - gte[(0, 0, 0)]:+.4f} at {best} | train-chosen {chosen}: test {gte[chosen] - gte[(0, 0, 0)]:+.4f}", flush=True)
    out[f"ps{s}"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in res.items()}
  json.dump(out, open("docs/artifacts/prism_canyon.json", "w"), indent=1)

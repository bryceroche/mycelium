"""Two-trees headroom (docs/V3_PRISM_TWO_TREES_PREREG.md; zero-GPU, numpy). Welford leaf centroids on the whitened F2 features,
shrunk toward the FAMILY tree (parent) and/or the CONTRACT tree (the leaf's parts: own round-1 colour + (role, incident factor's
round-1 colour)); fused with the F2 linear head (dump, pass 1); read per train-count band and through Juliet (ANS)."""
import os, sys, json, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
import run_prism_f0f as F
from prism_juliet import wl2, role
from audit_context_headroom import tr, te
from sklearn.model_selection import GroupKFold
ROWS, D, PAR, C2, NC = AF.ROWS, AF.D, AF.PAR, AF.C2, AF.NC
SEEDS = [int(s) for s in os.environ.get("TT_SEEDS", "5,6").split(",")]
KAPPAS = (1, 3, 10, 30, 100); TAUS = (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.25, 0.5, 1, 2, 4); BETAS = (0, 0.25, 0.5, 1, 2); ARMS = ("T0", "T1", "T2", "T12")

# ---- the contract tree: parts per leaf (exact; one signature per leaf, checked) ----
sig = {}
for i, r in enumerate(ROWS):
  h = wl2(r["fnf"], r["query"]); rel = [f for f in r["fnf"] if f["ftype"] == "rel"]
  for m, v in enumerate(r["givens"]):
    c = int(D["r2"][i, m]); ps = [("own", h[1][("v", v)])]
    for k, f in enumerate(rel):
      ps += [(role(f["op"], j), h[1][("f", k)]) for j, a in enumerate(f["args"]) if a == v]
      if f["result"] == v: ps.append(("res", h[1][("f", k)]))
    s = tuple(sorted(ps))
    if c < C2: assert sig.setdefault(c, s) == s, "a leaf with two contracts"
PIDX = {p: k for k, p in enumerate(sorted({p for s in sig.values() for p in s}))}
LP = np.zeros((C2, len(PIDX)))                                           # leaf x part multiplicity
for c, s in sig.items():
  for p in s: LP[c, PIDX[p]] += 1
LPn = LP / LP.sum(1, keepdims=True)                                     # mean over a leaf's parts
PM = np.zeros((C2, PAR.max() + 1)); PM[np.arange(C2), PAR[:C2]] = 1     # leaf -> parent


def centroids(X, y):
  """Welford sums (exact means) per leaf, merged up both trees. -> n (C2,), mu (C2,d), mu_par[leaf] (C2,d), mu_parts[leaf] (C2,d)."""
  S = np.zeros((C2, X.shape[1])); n = np.bincount(y[y < C2], minlength=C2).astype(float)
  np.add.at(S, y[y < C2], X[y < C2])
  mu = S / np.maximum(n, 1)[:, None]
  Sp, Np = PM.T @ S, PM.T @ n; mpar = (Sp / np.maximum(Np, 1)[:, None])[PAR[:C2]]
  occ = (LP > 0).astype(float); Sq, Nq = occ.T @ S, occ.T @ n; mq = Sq / np.maximum(Nq, 1)[:, None]
  return n, mu, mpar, LPn @ mq


def logits(X, cent, arm, kappa):
  n, mu, mpar, mparts = cent
  if arm == "T0": mt, ok = mu, n > 0
  else:
    tgt = {"T1": mpar, "T2": mparts, "T12": 0.5 * (mpar + mparts)}[arm]
    mt = (n[:, None] * mu + kappa * tgt) / (n + kappa)[:, None]; ok = np.ones(C2, bool)
  G = 2 * X @ mt.T - (mt * mt).sum(1)[None, :]                            # -||x - mu||^2 up to a per-row constant
  return G, ok, np.log(n + 1)


def to_p(G, ok, lp, tau, d):
  L = G / (tau * d) + lp; L = np.where(ok[None, :], L, -1e30); L -= L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
  out = np.full((len(P), NC), 1e-12); out[:, :C2] = P; return out


def fine_acc(P, y, m=None):
  ok = P.argmax(-1) == y; return float(ok.mean() if m is None else ok[m].mean())


if __name__ == "__main__":
  out = {}
  Y_TR, Y_TE = AF.Y_TR, AF.Y_TE
  cnt = np.bincount(Y_TR[Y_TR < C2], minlength=NC); cte = cnt[Y_TE]
  BANDS = {"lt30": cte < 30, "30_100": (cte >= 30) & (cte < 100), "lt100": cte < 100, "ge100": cte >= 100}
  # the relay's arithmetic: problems with >= 1 tail mention
  tailp = {i for i in te if AF.JS.get(i) is not None and (cnt[D["r2"][i, :len(ROWS[i]["values"])]] < 100).any()}
  for s in SEEDS:
    Xtr, ytr, grp, Xte, _ = F.features(s, 1024)
    mu0, sd0 = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr = (Xtr - mu0) / sd0; Xte = (Xte - mu0) / sd0; d = Xtr.shape[1]
    Z = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz"); Ltr, Lte = Z["oof1"].astype(np.float64), Z["te1"].astype(np.float64)
    folds = list(GroupKFold(5).split(Xtr, ytr, grp)); res = {"bands_share": {k: float(v.mean()) for k, v in BANDS.items()}}
    res["LR"] = dict(fine=fine_acc(Lte, Y_TE), **{b: fine_acc(Lte, Y_TE, m) for b, m in BANDS.items()},
                     coarse=float(((Lte @ AF.SUB.T).argmax(-1) == AF.R1_TE).mean()), ANS=AF.ans_read(te, AF.OFF_TE, Lte)["ANS"])
    ans_tail = AF.ans_read([i for i in te if i in tailp], AF.OFF_TE, Lte)["ANS"]; ans_rest = AF.ans_read([i for i in te if i not in tailp and AF.JS.get(i) is not None], AF.OFF_TE, Lte)["ANS"]
    res["relay_check"] = dict(tail_problem_share=len(tailp) / 585, LR_ANS_tail=ans_tail, LR_ANS_rest=ans_rest)
    fold_cent = [(b_, centroids(Xtr[a], Y_TR[a])) for a, b_ in folds]; full_cent = centroids(Xtr, Y_TR)
    for arm in ARMS:
      best = None
      for kappa in (KAPPAS if arm != "T0" else (0,)):
        GS = [(b_,) + logits(Xtr[b_], c, arm, kappa) for b_, c in fold_cent]
        for tau in TAUS:
          OOF = np.zeros((len(Xtr), NC))
          for b_, G, ok, lp in GS: OOF[b_] = to_p(G, ok, lp, tau, d)
          ll = float(np.log(np.maximum(OOF[np.arange(len(OOF)), Y_TR], 1e-12)).mean())
          if best is None or ll > best[0]: best = (ll, kappa, tau, OOF)
      ll, kappa, tau, OOF = best
      bfus = max(BETAS, key=lambda b: (fine_acc(np.log(Ltr + 1e-12) + b * np.log(OOF), Y_TR), -b))
      oof_fused = fine_acc(np.log(Ltr + 1e-12) + bfus * np.log(OOF), Y_TR)
      Pc = to_p(*logits(Xte, full_cent, arm, kappa), tau, d)
      lf = np.log(Lte + 1e-12) + bfus * np.log(Pc); Pf = np.exp(lf - lf.max(1, keepdims=True)); Pf /= Pf.sum(1, keepdims=True)
      rec = dict(kappa=kappa, tau=tau, oof_ll=ll, beta=bfus, oof_fine_cent=fine_acc(OOF, Y_TR), oof_fine_fused=oof_fused)
      for nm, P in (("cent", Pc), ("fused", Pf)):
        rec[nm] = dict(fine=fine_acc(P, Y_TE), **{b: fine_acc(P, Y_TE, m) for b, m in BANDS.items()},
                       coarse=float(((P @ AF.SUB.T).argmax(-1) == AF.R1_TE).mean()), ANS=AF.ans_read(te, AF.OFF_TE, P)["ANS"])
      res[arm] = rec; print(f"[tt] ps{s} {arm} " + json.dumps(rec, default=lambda x: round(x, 4)), flush=True)
    win = max(("T1", "T2", "T12"), key=lambda a: res[a]["oof_fine_fused"]); res["train_chosen"] = win
    print(f"[tt] ps{s} LR {json.dumps(res['LR'])} | relay {json.dumps(res['relay_check'])} | chosen {win}: fused lt100 "
          f"{res[win]['fused']['lt100'] - res['LR']['lt100']:+.4f} fine {res[win]['fused']['fine'] - res['LR']['fine']:+.4f} "
          f"ANS {res[win]['fused']['ANS'] - res['LR']['ANS']:+.4f}", flush=True)
    out[f"ps{s}"] = res
  json.dump(out, open("docs/artifacts/prism_two_trees.json", "w"), indent=1, default=float)

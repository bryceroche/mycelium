"""Prism CRF (docs/V3_PRISM_CRF_PREREG.md): the reader trained on Juliet's CHOICE. One linear map W (d x 283) + bias over the F2
pass-1 features. Loss = mean per-mention CE + MU * mean over train Juliet problems of -log sum_{gold-leaf states} softmax over the
problem's candidate list (gold states + 192 hardest + 64 random competitors by the F2 OOF scores; fixed once) + (1/(2Cn))||W||^2.
A state's score = sum of its mentions' logits (equal, up to a per-problem constant, to Juliet's sum of log-softmax).
Heavy matmuls on the GPU (tinygrad); the (n x 283) CE / state softmax in numpy; scipy L-BFGS (m=10) drives.
Envs: CRF_PSEED (5), CRF_MU (1.0), CRF_WITNESS (0/1), CRF_TOL (1e-9)."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
import run_prism_f0f as F
from audit_context_headroom import tr, te
from tinygrad import Tensor
NC, C2 = AF.NC, AF.C2; C = 0.001; KH, KR = 192, 64
PSEED = int(os.environ.get("CRF_PSEED", "5")); MU = float(os.environ.get("CRF_MU", "1.0")); WIT = os.environ.get("CRF_WITNESS", "0") == "1"


def build_lists(Ltr, rng):
  """per train Juliet problem: (flat mention offset, (S, n) leaf tuples, gold mask (S,)), competitors chosen by F2 OOF log-probs."""
  out = []; lp = np.log(np.maximum(Ltr, 1e-9))
  for i in tr:
    if AF.JS.get(i) is None: continue
    R, _ = AF.JS[i]; n = R.shape[1]; o = AF.OFF_TR[i]; U = np.unique(R, axis=0); g = AF.D["r2"][i, :n]
    gold = (U == g[None, :]).all(1)
    if not gold.any(): continue
    neg = np.where(~gold)[0]; sc = lp[o + np.arange(n)[None, :], U[neg]].sum(-1)
    hard = neg[np.argsort(-sc)[:KH]]; rest = np.setdiff1d(neg, hard)
    rnd = rng.choice(rest, size=min(KR, len(rest)), replace=False) if len(rest) else rest
    keep = np.concatenate([np.where(gold)[0], hard, rnd]); out.append((o, U[keep], gold[keep]))
  return out


class Obj:
  def __init__(self, X, y, lists, mu, np64=False):
    self.np64 = np64; self.X = X if np64 else None
    self.n, self.d = X.shape; self.y = y; self.lists = lists; self.mu = mu; self.lam = 1.0 / (2 * C * self.n)
    if not np64: self.Xg = Tensor(X.astype(np.float32)).realize(); self.XTg = Tensor(np.ascontiguousarray(X.T.astype(np.float32))).realize()
    self.mask = np.zeros(NC); self.mask[np.bincount(y, minlength=NC) == 0] = -1e4; self.nev = 0

  def __call__(self, theta):
    W = theta[:self.d * NC].reshape(self.d, NC); b = theta[self.d * NC:]
    Lg = (self.X @ W if self.np64 else (self.Xg @ Tensor(W.astype(np.float32))).numpy().astype(np.float64)) + b + self.mask
    m = Lg.max(1, keepdims=True); E = np.exp(Lg - m); Z = E.sum(1, keepdims=True); P = E / Z
    ce = float((np.log(Z[:, 0]) + m[:, 0] - Lg[np.arange(self.n), self.y]).mean())
    G = P.copy(); G[np.arange(self.n), self.y] -= 1; G /= self.n
    crf = 0.0
    if self.mu > 0 and self.lists:
      k = len(self.lists)
      for o, U, gm in self.lists:
        n = U.shape[1]; rows = o + np.arange(n)[None, :]; s = Lg[rows, U].sum(-1)
        sm = s.max(); e = np.exp(s - sm); zt = e.sum(); zg = e[gm].sum()
        crf += np.log(zt) - np.log(zg); w = (e / zt - np.where(gm, e / zg, 0.0)) * (self.mu / k)
        np.add.at(G, (np.broadcast_to(rows, U.shape).ravel(), U.ravel()), np.repeat(w, n))
      crf /= k
    gW = (self.X.T @ G if self.np64 else (self.XTg @ Tensor(G.astype(np.float32))).numpy().astype(np.float64)) + 2 * self.lam * W
    f = ce + self.mu * crf + self.lam * float((W * W).sum()); self.nev += 1; self.last = (ce, crf)
    return f, np.concatenate([gW.ravel(), G.sum(0)])


def fit(obj, theta0=None, tol=1e-9, maxiter=3000):
  th = np.zeros(obj.d * NC + NC) if theta0 is None else theta0
  r = minimize(obj, th, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=10, ftol=tol, gtol=1e-7))
  return r.x, r


def probs(theta, X, d, mask):
  W = theta[:d * NC].reshape(d, NC); b = theta[d * NC:]; L = X @ W + b + mask; L -= L.max(1, keepdims=True); P = np.exp(L); return P / P.sum(1, keepdims=True)


if __name__ == "__main__":
  t0 = time.time(); Xtr, _, grp, Xte, _ = F.features(PSEED, 1024); Ytr = AF.Y_TR
  Z = np.load(f".cache/PRISM_F2L_P1024_ps{PSEED}_dump_probs.npz"); lists = build_lists(Z["oof1"].astype(np.float64), np.random.default_rng(PSEED))
  ng = sum(int(g.sum()) for _, _, g in lists); ns = sum(len(g) for _, _, g in lists)
  print(f"[crf] ps{PSEED} lists: {len(lists)} problems, {ns} states ({ng} gold) | {time.time() - t0:.0f}s", flush=True)
  if WIT:
    # W-1: gradient check (central differences along random directions) on a small problem subset, MU = 1
    sub = lists[:40]; rows = np.unique(np.concatenate([o + np.arange(U.shape[1]) for o, U, _ in sub]))
    remap = {r: k for k, r in enumerate(rows)}; sub2 = [(remap[o], U, g) for o, U, g in sub]
    ob = Obj(Xtr[rows].astype(np.float64), Ytr[rows], sub2, 1.0, np64=True); rng = np.random.default_rng(0)
    th = rng.normal(0, 1e-3, ob.d * NC + NC); f0, g0 = ob(th); errs = []
    for _ in range(4):
      v = rng.normal(0, 1, th.shape); v /= np.linalg.norm(v); h = 1e-4
      fd = (ob(th + h * v)[0] - ob(th - h * v)[0]) / (2 * h); errs.append(abs(fd - g0 @ v) / max(abs(fd), 1e-12))
    print(f"[crf] W-1 gradient check rel err {['%.2e' % e for e in errs]} -> {'PASS' if max(errs) < 1e-3 else 'FAIL'}", flush=True)
    # W-2: MU = 0 reproduces the F2 pass-1 full fit (banked train objective, test fine accuracy)
    ob = Obj(Xtr, Ytr, [], 0.0); th, r = fit(ob); bk = json.load(open(f".cache/PRISM_F2L_P1024_ps{PSEED}.json"))["passes"][0]
    Pte = probs(th, Xte, ob.d, ob.mask); acc = float((Pte.argmax(1) == AF.Y_TE).mean()); A = AF.ans_read(te, AF.OFF_TE, Pte)["ANS"]
    print(f"[crf] W-2 MU=0: obj {r.fun:.5f} vs F2 {bk['train_obj']:.5f}; test fine {acc:.4f} vs {bk['r2_all']:.4f}; ANS {A:.4f} vs {bk['ANS']:.4f}; "
          f"{ob.nev} evals {time.time() - t0:.0f}s -> {'PASS' if abs(r.fun - bk['train_obj']) < 2e-3 and abs(acc - bk['r2_all']) < 0.005 else 'FAIL'}", flush=True)
    np.save(f".cache/PRISM_CRF_mu0_ps{PSEED}.npy", th); sys.exit(0)
  th0 = np.load(f".cache/PRISM_CRF_mu0_ps{PSEED}.npy") if os.path.exists(f".cache/PRISM_CRF_mu0_ps{PSEED}.npy") else None
  ob = Obj(Xtr, Ytr, lists, MU); th, r = fit(ob, th0)
  Pte = probs(th, Xte, ob.d, ob.mask); acc = float((Pte.argmax(1) == AF.Y_TE).mean())
  rec = dict(pseed=PSEED, mu=MU, obj=float(r.fun), ce=ob.last[0], crf=ob.last[1], evals=ob.nev, fine=acc,
             coarse=float(((Pte @ AF.SUB.T).argmax(-1) == AF.R1_TE).mean()), ANS=AF.ans_read(te, AF.OFF_TE, Pte)["ANS"], sec=round(time.time() - t0))
  print(f"[crf] RESULT " + json.dumps(rec), flush=True); json.dump(rec, open(f".cache/PRISM_CRF_mu{MU:g}_ps{PSEED}.json", "w"))
  np.save(f".cache/PRISM_CRF_mu{MU:g}_ps{PSEED}.npy", th)

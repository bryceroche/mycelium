"""Batched L-BFGS for the Prism readers (perf, 12-16). Solves G multinomial L2 logistic regressions that share one design matrix
X (n, d) at once: problem g minimises  sum_i S[i,g] * CE(x_i W_g + b_g, y_i) + lam_g * ||W_g||^2  (bias unpenalised); with S[:,g] =
1/n_g on g's rows this is exactly F.fit's / sklearn's objective (lambda = 1/(2 C n_g)). Folds + the full fit = one batch.

Everything lives on the GPU (tinygrad): the loss and gradient are written out by hand (two matmuls in the fast A.T @ B layout:
logits = XT.T @ W, grad = X.T @ R), and the L-BFGS two-loop runs over a fixed-size history buffer (shapes fixed -> TinyJit).
Line search = per-problem Armijo backtracking. A problem stops when its relative objective change < tol for `patience`
consecutive iterations (or max_iter); converged problems are frozen (their step is masked to zero)."""
import time
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes


def _ceil(x, m): return (x + m - 1) // m * m


class BatchedLR:
  def __init__(self, X, y, S, lam, K, m=10, pad=256, precond="bohning", beta=0.5, bfloor=1e-3):
    n, d = X.shape; G = S.shape[1]; self.n, self.d, self.G, self.K, self.m = n, d, G, K, m
    self.d1 = _ceil(d + 1, 64); self.np_ = _ceil(n, pad)
    Xa = np.zeros((self.np_, self.d1), np.float32); Xa[:n, :d] = X; Xa[:n, d] = 1.0          # bias column at row d of W
    Sp = np.zeros((self.np_, G), np.float32); Sp[:n] = S
    Y = np.zeros((self.np_, K), np.float32); Y[np.arange(n), y] = 1.0
    pen = np.ones((self.d1, 1, 1), np.float32); pen[d] = 0.0                                    # bias unpenalised
    present = (Sp.T @ Y) > 0                                                                    # (G, K): classes seen by problem g
    cm = np.where(present, 0.0, -1e4).astype(np.float32)                                        # absent classes leave the softmax
    self.cmask = Tensor(cm.reshape(1, G, K)).realize(); self.present = present                  # (sklearn's form: no -inf drift)
    self.X = Tensor(Xa).contiguous().realize(); self.XT = Tensor(np.ascontiguousarray(Xa.T)).contiguous().realize()
    self.S = Tensor(Sp).realize(); self.Y = Tensor(Y).realize(); self.lam = Tensor(np.asarray(lam, np.float32).reshape(1, G, 1)).realize()
    self.pen = Tensor(pen).realize()
    D = (self.d1, G, K)
    self.W = Tensor.zeros(*D).contiguous().realize(); self.g = Tensor.zeros(*D).contiguous().realize()
    self.f = Tensor.zeros(G).contiguous().realize()
    self.Sh = Tensor.zeros(m, *D).contiguous().realize(); self.Yh = Tensor.zeros(m, *D).contiguous().realize()
    self.rho = Tensor.zeros(m, G).contiguous().realize()                                       # 0 = empty / skipped slot
    self.p = Tensor.zeros(*D).contiguous().realize(); self.Wt = Tensor.zeros(*D).contiguous().realize()
    self.ft = Tensor.zeros(G).contiguous().realize(); self.gt = Tensor.zeros(*D).contiguous().realize()
    self.gam = Tensor.ones(G).contiguous().realize()
    self.trace = None; self.precond = precond
    if precond:                       # Boehning-bound preconditioner: H0_g = (beta * Xa'Xa/n + 2 lam_g I)^-1, one eigh (CPU, float64)
      A = Xa[:n].astype(np.float64).T @ Xa[:n].astype(np.float64) / n; ev, Q = np.linalg.eigh(A)
      # per-class curvature scale: "class" = pi_k (1 - pi_k) of problem g's training labels (floored), "bohning" = beta for all
      pi = (Sp.T @ Y).astype(np.float64)                                                        # (G, K) class shares per problem
      bk = np.maximum(pi * (1 - pi), bfloor) if precond == "class" else np.full((G, K), beta)
      dg = 1.0 / (bk[None] * np.maximum(ev, 0.0)[:, None, None] + 2.0 * np.asarray(lam, np.float64)[None, :, None])  # (d1, G, K)
      Qf = Q.astype(np.float32); self.Q = Tensor(Qf).contiguous().realize(); self.QT = Tensor(np.ascontiguousarray(Qf.T)).contiguous().realize()
      self.dg = Tensor(dg.astype(np.float32)).contiguous().realize()
    self._eval = TinyJit(self._eval_impl); self._dir = TinyJit(self._dir_impl); self._push = TinyJit(self._push_impl)

  # ---- loss + gradient at self.Wt -> self.ft, self.gt ----
  def _lossgrad(self, W):
    n, d1, G, K = self.np_, self.d1, self.G, self.K
    lg = (self.XT.T @ W.reshape(d1, G * K)).reshape(n, G, K) + self.cmask
    mx = lg.max(-1, keepdim=True); e = (lg - mx).exp(); se = e.sum(-1, keepdim=True)
    lse = se.log() + mx                                                                        # (n, G, 1)
    ce = (lse[..., 0] - (lg * self.Y.reshape(n, 1, K)).sum(-1))                                # (n, G)
    reg = (W * W * self.pen).sum((0, 2))                                                       # (G,)
    f = (ce * self.S).sum(0) + self.lam.reshape(G) * reg
    R = (e / se - self.Y.reshape(n, 1, K)) * self.S.reshape(n, G, 1)
    g = (self.X.T @ R.reshape(n, G * K)).reshape(d1, G, K) + 2 * self.lam * self.pen * W
    return f, g

  def _eval_impl(self):
    f, g = self._lossgrad(self.Wt); self.ft.assign(f); self.gt.assign(g); return self.ft.realize(), self.gt.realize()

  def _h0(self, V):
    if not self.precond: return V
    d1, G, K = self.d1, self.G, self.K
    Z = (self.Q.T @ V.reshape(d1, G * K)).reshape(d1, G, K) * self.dg                         # Q' V  (fast A.T @ B layout)
    return (self.QT.T @ Z.reshape(d1, G * K)).reshape(d1, G, K)                                # Q Z

  @staticmethod
  def _dot(a, b): return (a * b).sum((-3, -1)) if a.ndim == 3 else (a * b).sum((1, 3))      # per-problem dot -> (G,) / (m, G)

  # ---- two-loop recursion: p = -H g (history ordered oldest .. newest along axis 0) ----
  def _dir_impl(self):
    q = self.g; al = []
    for j in range(self.m - 1, -1, -1):
      a = self.rho[j] * self._dot(self.Sh[j], q); al.append(a); q = q - a.reshape(1, -1, 1) * self.Yh[j]
    r = self.gam.reshape(1, -1, 1) * self._h0(q)
    for j in range(self.m):
      bta = self.rho[j] * self._dot(self.Yh[j], r); r = r + (al[self.m - 1 - j] - bta).reshape(1, -1, 1) * self.Sh[j]
    self.p.assign(-r); return self.p.realize(), self._dot(self.g, -r).realize()

  # ---- accept the step: history push (rolled), W, f, g ----
  def _push_impl(self, keep):
    # ORDER MATTERS (lazy graph): s, y must be materialised before W, g are overwritten (a bug that silently zeroed every pair)
    s = (self.Wt - self.W).contiguous(); yv = (self.gt - self.g).contiguous(); Tensor.realize(s, yv)
    sy = self._dot(s, yv); ss = self._dot(s, s); yy = self._dot(yv, yv)
    ok = (sy > 1e-8 * (ss * yy).sqrt() + 1e-30).cast(dtypes.float32) * keep                    # scale-free curvature guard + active
    yhy = self._dot(yv, self._h0(yv))                                                          # gam = s'y / y'H0 y
    okb = ok.reshape(1, -1, 1)
    nS = Tensor.cat(self.Sh[1:], (s * okb).unsqueeze(0)).contiguous(); nY = Tensor.cat(self.Yh[1:], (yv * okb).unsqueeze(0)).contiguous()
    nr = Tensor.cat(self.rho[1:], (ok / sy.maximum(1e-30)).unsqueeze(0)).contiguous()
    ng = (ok * (sy / yhy.maximum(1e-30)) + (1 - ok) * self.gam).contiguous(); Tensor.realize(nS, nY, nr, ng)
    self.Sh.assign(nS).realize(); self.Yh.assign(nY).realize(); self.rho.assign(nr).realize(); self.gam.assign(ng).realize()
    kb = keep.reshape(1, -1, 1)
    nW = (kb * self.Wt + (1 - kb) * self.W).contiguous(); nG = (kb * self.gt + (1 - kb) * self.g).contiguous()
    nf = (keep * self.ft + (1 - keep) * self.f).contiguous(); Tensor.realize(nW, nG, nf)
    self.W.assign(nW).realize(); self.g.assign(nG).realize(); self.f.assign(nf).realize()
    return self.rho

  def set_W(self, W0, b0):
    """warm start: W0 (G, d, K), b0 (G, K) (None entries -> zeros)."""
    Wn = np.zeros((self.d1, self.G, self.K), np.float32)
    for gi in range(self.G):
      if W0[gi] is not None: Wn[:self.d, gi] = W0[gi]; Wn[self.d, gi] = np.where(b0[gi] < -1e3, 0.0, b0[gi])
    self.W.assign(Tensor(Wn)).realize()

  def get_W(self):
    """absent classes get bias -1e4 (never predicted, as in sklearn); a warm start carries them back in, masked again."""
    Wn = self.W.numpy(); cm = np.where(self.present, 0.0, -1e4).astype(np.float32)
    return [Wn[:self.d, gi].copy() for gi in range(self.G)], [Wn[self.d, gi] + cm[gi] for gi in range(self.G)]

  def fit(self, tol=1e-9, patience=5, max_iter=3000, c1=1e-4, log=None):
    G = self.G; t0 = time.time()
    self.Sh.assign(Tensor.zeros(*self.Sh.shape)).realize(); self.Yh.assign(Tensor.zeros(*self.Yh.shape)).realize()
    self.rho.assign(Tensor.zeros(*self.rho.shape)).realize()
    self.Wt.assign(self.W).realize(); f, g = self._eval(); self.f.assign(f).realize(); self.g.assign(g).realize()
    if self.precond: self.gam.assign(Tensor.ones(G)).realize()
    else:
      gn = np.sqrt(self._dot(self.g, self.g).numpy()); self.gam.assign(Tensor((1.0 / np.maximum(gn, 1e-12)).astype(np.float32))).realize()
    fh = self.f.numpy().astype(np.float64); active = np.ones(G, bool); calm = np.zeros(G, int); it = np.zeros(G, int); evals = 1
    for k in range(1, max_iter + 1):
      p, gp = self._dir(); gp = gp.numpy()
      bad = (gp >= 0) & active                                                                  # not a descent direction: steepest
      if bad.any():                                                                             # descent, unit length, for those
        gn = np.sqrt(np.maximum(self._dot(self.g, self.g).numpy(), 1e-24)); mb = Tensor(bad.astype(np.float32)).reshape(1, -1, 1)
        sc = Tensor((1.0 / gn).astype(np.float32)).reshape(1, -1, 1)
        self.p.assign(mb * (-self.g * sc) + (1 - mb) * self.p).realize(); gp = self._dot(self.g, self.p).numpy()
      alpha = np.where(active, 1.0, 0.0); acc = ~active; fn = fh.copy()
      for _ in range(30):
        self.Wt.assign(self.W + Tensor(alpha.astype(np.float32)).reshape(1, -1, 1) * self.p).realize()
        ft, _ = self._eval(); ft = ft.numpy().astype(np.float64); evals += 1
        okA = (ft <= fh + c1 * alpha * gp) & ~acc & np.isfinite(ft)
        acc |= okA; fn = np.where(okA, ft, fn)
        if acc.all(): break
        alpha = np.where(acc, alpha, alpha * 0.5)
      if not acc.all():                                         # backtracking exhausted for some: re-evaluate at the accepted point
        self.Wt.assign(self.W + Tensor(np.where(active & acc, alpha, 0.0).astype(np.float32)).reshape(1, -1, 1) * self.p).realize()
        self._eval(); evals += 1
      keep = (active & acc).astype(np.float32); self._push(Tensor(keep).realize())
      if self.trace is not None: self.trace.append((alpha.copy(), acc.copy()))
      fnew = self.f.numpy().astype(np.float64); it += active
      rel = np.abs(fh - fnew) / np.maximum(np.abs(fh), 1e-12)
      calm = np.where(active & (rel < tol), calm + 1, 0); active &= ~(calm >= patience) & acc; fh = fnew
      if log and k % log == 0: print(f"[lbfgs] it {k} f {np.round(fh, 6).tolist()} active {int(active.sum())} evals {evals} {time.time() - t0:.1f}s", flush=True)
      if not active.any(): break
    return fh, it, evals, time.time() - t0


def fit_batch(X, y, groups_rows, C, K, W0=None, b0=None, batched=False, precond=False, **kw):
  """groups_rows: list of index arrays (rows of X each problem trains on). Returns (Ws, bs, f, iters, evals, secs).
  Measured 12-16 (P=1024, d=8192, G=6): one problem at a time is FASTER (9 ms/eval at K=102 vs 65 ms at G*K=612, and a shared
  line search pays the slowest problem's backtracking): 6 x ~8 s vs 154 s batched. Plain L-BFGS reaches 1.572987 on the full
  fit (the float32 floor; Boehning-preconditioned 1.572772, 3x slower); so the default is sequential, unpreconditioned."""
  n = len(X); G = len(groups_rows)
  if batched:
    S = np.zeros((n, G), np.float32); lam = np.zeros(G, np.float32)
    for gi, rows in enumerate(groups_rows): S[rows, gi] = 1.0 / len(rows); lam[gi] = 1.0 / (2 * C * len(rows))
    m = BatchedLR(X, y, S, lam, K, precond=precond)
    if W0 is not None: m.set_W(W0, b0)
    f, it, ev, sec = m.fit(**kw); Ws, bs = m.get_W(); return Ws, bs, f, it, ev, sec
  Ws, bs, fs, its, evs, t0 = [], [], [], [], 0, time.time()
  for gi, rows in enumerate(groups_rows):
    m = BatchedLR(X[rows], y[rows], np.full((len(rows), 1), 1.0 / len(rows), np.float32), [1.0 / (2 * C * len(rows))], K, precond=precond)
    if W0 is not None and W0[gi] is not None: m.set_W([W0[gi]], [b0[gi]])
    f, it, ev, _ = m.fit(**kw); W, b = m.get_W(); Ws.append(W[0]); bs.append(b[0]); fs.append(f[0]); its.append(it[0]); evs += ev
  return Ws, bs, np.array(fs), np.array(its), evs, time.time() - t0

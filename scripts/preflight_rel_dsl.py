"""Pre-flight probes for a rel-DSL wave form, at init, BEFORE any GPU run (memory: feedback-audit-bind-unbind-pairing).
  RELABEL  logits under two different symbol draws (same items): max |d| (the canonical §14 relabel-invariance test)
  DECODE   a factor's given-member count decodable (ridge, held-out items, 4 fresh symbol draws) from the breath-0 factor read the
           form actually uses (m_f * conj(a_f) or m_f * a_f; symbol-free forms build the anchors without symbols)
Usage: python scripts/preflight_rel_dsl.py FORM"""
import os, sys, json
FORM = sys.argv[1]; os.environ["RD_FORM"] = FORM; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor, dtypes
import run_rel_dsl_pure as M
from run_rel_dsl_pure import cmul, unit, phasor, onehot, P
from mycelium import rel_dsl as RD
_, sh, mi, de = RD.load_depth2(0.03125); Pd = M.init_params(0); its = de[:128]; out = {"form": FORM}
L = []
for seed in (11, 12):
  arrs, ids = RD.batch(its, np.random.default_rng(seed), fixed=True); Pi, Pm = M.extras(arrs, np.random.default_rng(1)); bt, idt = M.tens(arrs, ids)
  L.append(M.forward(Pd, bt, idt, Pi, Pm).numpy())
m = (np.abs(L[0]) < 1e3) & (np.abs(L[1]) < 1e3); out["relabel_max_abs_diff"] = float(np.abs(L[0] - L[1])[m].max())
X, y, grp = [], [], []
for rep in range(4):
  arrs, ids = RD.batch(its, np.random.default_rng(100 + rep), fixed=True); Pi, _ = M.extras(arrs, None); bt, idt = M.tens(arrs, ids)
  vf, vm, fo, fm, A, Rz, Mz, pm, tg, dv = bt; C = [A, Rz, Mz]; B, V = vf.shape; F = fo.shape[1]; rr = [phasor(Pd[f"rho{r}"]) for r in range(3)]
  er, ei = (Tensor.ones(B, V, P), Tensor.zeros(B, V, P)) if M.SYMFREE else phasor(onehot(idt, RD.NID) @ Pd["theta"])
  vr0, vi0 = cmul(er, ei, *phasor(onehot(vf, 4) @ Pd["flag"]))
  zr_, zi_ = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
  for r in range(3): br_, bi_ = cmul(er, ei, *rr[r]); zr_ = zr_ + C[r] @ br_; zi_ = zi_ + C[r] @ bi_
  fr0, fi0 = cmul(*unit(zr_, zi_), *phasor(onehot(fo, 4) @ Pd["op"]))
  S = Pi[:, :1].sum(1); ar, ai = unit(S @ vr0.cat(fr0, dim=1), S @ vi0.cat(fi0, dim=1)); afr, afi = ar[:, V:], ai[:, V:]
  known = (vf.cast(dtypes.int) % 2 == 1).cast(dtypes.float); kr, ki = phasor(Pd["known"]); kn = known.unsqueeze(-1)
  tr_, ti_ = cmul(vr0, vi0, kn * kr + (1 - kn), kn * ki); mr, mi_ = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
  for r in range(3): br_, bi_ = cmul(tr_, ti_, *rr[r]); mr = mr + C[r] @ br_; mi_ = mi_ + C[r] @ bi_
  cr, ci = cmul(mr, mi_, afr, -afi if M.CONJ else afi); X.append(np.concatenate([cr.numpy(), ci.numpy()], -1))
  inc = (arrs[4] + arrs[5] + arrs[6]) > 0; ngiv = (inc * (arrs[0] % 2 == 1)[:, None, :]).sum(-1); isrel = arrs[3] & (arrs[2] != RD.OPS["given"])
  y.append(np.where(isrel, ngiv, -1)); grp.append(np.tile(np.arange(B)[:, None], (1, F)))
y = np.concatenate(y).ravel(); g = np.concatenate(grp).ravel(); keep = y >= 0; trm, tem = (g % 2 == 0) & keep, (g % 2 == 1) & keep
Xk = np.concatenate(X).reshape(len(y), -1); mu = Xk[trm].mean(0); Xc = Xk - mu; ym = y[trm].mean()
w = np.linalg.solve(Xc[trm].T @ Xc[trm] + 10.0 * np.eye(Xc.shape[1]), Xc[trm].T @ (y[trm] - ym)); pred = Xc[tem] @ w + ym
out["given_count_R2"] = round(float(1 - ((y[tem] - pred) ** 2).sum() / ((y[tem] - y[tem].mean()) ** 2).sum()), 3)
print(json.dumps(out)); json.dump(out, open(f"docs/artifacts/rel_dsl_preflight_{FORM}.json", "w"), indent=1)

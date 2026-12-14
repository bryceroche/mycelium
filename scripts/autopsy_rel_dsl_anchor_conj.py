"""Zero-GPU representability probe (2026-12-13): can a factor's GIVEN-member count be read symbol-independently from its message?
As built (forms 4-6): msg uses m_f * a_f (bound WITH the factor anchor; the random per-item symbols never cancel).
Conjugate-mirror form: m_f * conj(a_f) (the anchor's symbols cancel each member's own symbol; crosstalk remains).
Breath-0 state as the engine builds it (init params, WB form, prism anchors), fresh symbol draws per item. Ridge readout on Re/Im
features, fit on half the factors, R^2 on the other half (factors from different items)."""
import os, sys, json
os.environ["RD_FORM"] = "WB"; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor, dtypes
import run_rel_dsl_pure as M
from run_rel_dsl_pure import cmul, unit, phasor, onehot, P
from mycelium import rel_dsl as RD
_, sh, mi, de = RD.load_depth2(0.03125); Pd = M.init_params(0); res = {}
for name, its in (("deep", de[:256]), ("mid", mi[:256])):
  X = {"as_built": [], "conj": []}; y = []; grp = []
  for rep in range(4):                                            # 4 fresh symbol draws per item
    arrs, ids = RD.batch(its, np.random.default_rng(100 + rep), fixed=True); Pi, _ = M.extras(arrs, None); bt, idt = M.tens(arrs, ids)
    vf, vm, fo, fm, A, Rz, Mz, pm, tg, dv = bt; C = [A, Rz, Mz]; B, V = vf.shape; F = fo.shape[1]
    rr = [phasor(Pd[f"rho{r}"]) for r in range(3)]
    er, ei = phasor(onehot(idt, RD.NID) @ Pd["theta"]); vr0, vi0 = cmul(er, ei, *phasor(onehot(vf, 4) @ Pd["flag"]))
    zr_, zi_ = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
    for r in range(3): br_, bi_ = cmul(er, ei, *rr[r]); zr_ = zr_ + C[r] @ br_; zi_ = zi_ + C[r] @ bi_
    fr0, fi0 = cmul(*unit(zr_, zi_), *phasor(onehot(fo, 4) @ Pd["op"]))
    S = Pi[:, :1].sum(1); ar, ai = unit(S @ vr0.cat(fr0, dim=1), S @ vi0.cat(fi0, dim=1)); afr, afi = ar[:, V:], ai[:, V:]
    known = (vf.cast(dtypes.int) % 2 == 1).cast(dtypes.float); kr, ki = phasor(Pd["known"]); kn = known.unsqueeze(-1)
    tr_, ti_ = cmul(vr0, vi0, kn * kr + (1 - kn), kn * ki)
    mr, mi_ = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
    for r in range(3): br_, bi_ = cmul(tr_, ti_, *rr[r]); mr = mr + C[r] @ br_; mi_ = mi_ + C[r] @ bi_
    for key, (cr, ci) in (("as_built", cmul(mr, mi_, afr, afi)), ("conj", cmul(mr, mi_, afr, -afi))):
      X[key].append(np.concatenate([cr.numpy(), ci.numpy()], -1))
    inc = (arrs[4] + arrs[5] + arrs[6]) > 0; ngiv = (inc * (arrs[0] % 2 == 1)[:, None, :]).sum(-1); isrel = arrs[3] & (arrs[2] != RD.OPS["given"])
    y.append(np.where(isrel, ngiv, -1)); grp.append(np.tile(np.arange(B)[:, None], (1, F)))
  y = np.concatenate(y).ravel(); g = np.concatenate(grp).ravel(); keep = y >= 0; tr_m = (g % 2 == 0) & keep; te_m = (g % 2 == 1) & keep
  res[name] = {}
  for key in X:
    Xk = np.concatenate(X[key]).reshape(len(y), -1); mu = Xk[tr_m].mean(0); Xc = Xk - mu; ym = y[tr_m].mean()
    w = np.linalg.solve(Xc[tr_m].T @ Xc[tr_m] + 10.0 * np.eye(Xc.shape[1]), Xc[tr_m].T @ (y[tr_m] - ym))
    pred = Xc[te_m] @ w + ym; r2 = 1 - ((y[te_m] - pred) ** 2).sum() / ((y[te_m] - y[te_m].mean()) ** 2).sum()
    res[name][key] = round(float(r2), 3)
  print(name, "given-count R^2 (held-out items):", res[name], "| n factors", int(keep.sum()), flush=True)
json.dump(res, open("docs/artifacts/rel_dsl_anchor_conj_probe.json", "w"), indent=1)

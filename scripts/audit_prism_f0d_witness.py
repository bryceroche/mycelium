"""F0dW (CPU) for docs/V3_PRISM_FORM0D_PREREG.md: (a) eval path == forward (each config); (b) every parameter gets a gradient, the Tree
buffers get none; (c) zip-code geometry: sibling cos ~0.5, non-sibling ~0; (d) TREE: two online Welford updates from N=0 equal the
exact running class means of w; (e) rebuild_tree equals the numpy class means over the same problems."""
import os, sys, importlib, json
os.environ["DEV"] = "CPU"
import numpy as np
sys.path.insert(0, "scripts")
from tinygrad import Tensor
res = {}
for lanes in ("0", "1"):
  for codes in ("RAND", "ZIP", "TREE"):
    os.environ["P0D_LANES"], os.environ["P0D_CODES"] = lanes, codes
    import run_prism_f0d as F; importlib.reload(F); import run_prism_f1 as PF
    tr, te = PF.splits(); Pd = F.init_params(0); idx = te[:64]; bt = PF.batch(idx, "F1")
    a = F.forward(Pd, bt)[0].numpy(); b = F.run_eval(Pd, idx); key = f"L{lanes}_{codes}"
    for t in Pd.values(): t.requires_grad = True
    with Tensor.train(): F.loss_fn(F.forward(Pd, bt)[0], bt).backward()
    res[key] = dict(eval_diff=float(np.abs(a - b).max()), missing=[k for k, t in Pd.items() if t.grad is None],
                    tree_grads=[k for k, t in F.TR_.items() if t.grad is not None])
    for t in Pd.values(): t.requires_grad = False; t.grad = None
    if codes == "ZIP" and lanes == "0":
      z = F.ZR + 1j * F.ZI; S = PF.DATA["SUB"]; par = S.argmax(0); has = S.sum(0) > 0
      cs = lambda i, j: float(np.real(np.vdot(z[i], z[j])) / F.P)
      sib = [cs(i, j) for i in range(F.C2) for j in range(i + 1, F.C2) if has[i] and has[j] and par[i] == par[j]][:500]
      non = [cs(i, j) for i in range(0, F.C2, 3) for j in range(i + 1, F.C2, 7) if has[i] and has[j] and par[i] != par[j]][:500]
      res["zip_cos"] = dict(sibling=round(float(np.mean(sib)), 3), other=round(float(np.mean(non)), 3))
    if codes == "TREE" and lanes == "1":
      b1, b2 = PF.batch(tr[:64], "F1"), PF.batch(tr[64:128], "F1")
      W = []; Y = []
      for bb in (b1, b2):
        _, sr, si = F.forward(Pd, bb); F.welford_update(sr, si, bb); Tensor.realize(*F.TR_.values())
        w = (sr.numpy() + 1j * si.numpy()); ok = (bb["mmask"].numpy() > 0) & (bb["r2"].numpy() >= 0)
        W.append(w[ok]); Y.append(bb["r2"].numpy()[ok])
      W, Y = np.concatenate(W), np.concatenate(Y); M = F.TR_["MR"].numpy() + 1j * F.TR_["MI"].numpy(); N = F.TR_["N"].numpy()
      err = max(np.abs(M[c] - W[Y == c].mean(0)).max() for c in np.unique(Y))
      res["welford_online"] = dict(max_err=float(err), counts_ok=bool(all(N[c] == (Y == c).sum() for c in np.unique(Y))))
      sub = tr[:130]; Sr, Si, Nn = F.rebuild_tree(Pd, sub)
      Ws, Ys = [], []
      for s in range(0, len(sub), 64):
        bb = PF.batch(sub[s:s + 64], "F1"); _, sr, si = F.forward(Pd, bb); ok = (bb["mmask"].numpy() > 0) & (bb["r2"].numpy() >= 0)
        Ws.append((sr.numpy() + 1j * si.numpy())[ok]); Ys.append(bb["r2"].numpy()[ok])
      Ws, Ys = np.concatenate(Ws), np.concatenate(Ys); M = F.TR_["MR"].numpy() + 1j * F.TR_["MI"].numpy()
      res["rebuild"] = dict(max_err=float(max(np.abs(M[c] - Ws[Ys == c].mean(0)).max() for c in np.unique(Ys))),
                            counts_ok=bool(all(F.TR_["N"].numpy()[c] == (Ys == c).sum() for c in np.unique(Ys))))
ok = all(v["eval_diff"] <= 1e-4 and not v["missing"] and not v["tree_grads"] for k, v in res.items() if k.startswith("L")) \
  and res["welford_online"]["max_err"] < 1e-4 and res["welford_online"]["counts_ok"] and res["rebuild"]["max_err"] < 1e-4 and res["rebuild"]["counts_ok"] \
  and res["zip_cos"]["sibling"] > 0.3 and abs(res["zip_cos"]["other"]) < 0.1
res["PASS"] = bool(ok); print(json.dumps(res, indent=1)); json.dump(res, open("docs/artifacts/prism_f0d_witness.json", "w"))

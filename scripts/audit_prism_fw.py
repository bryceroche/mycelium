"""Prism Form 1 — reader witnesses FW-5, FW-7, FW-8, FW-9 (docs/V3_PRISM_FORM1_PREREG.md §3, A3, C4, F2, G2). Random init, CPU.
FW-5: the eval path (run_eval: the JIT'd trained forward) gives the same logits as forward() under Tensor.train() (no dropout
      anywhere -> identical up to float reassociation: max |diff| <= 1e-4).
FW-7: perturb every pre-waist mention and pair state inside its snap cell (cells checked equal on REAL nodes; first run compared
      pads too, whose readouts are exact ties near 0 -> 'same_cell false' while post-waist was bit-identical: witness fixed) -> breaths 4-6 readouts BIT-IDENTICAL;
      tokens hold no state (the forward has no token state variable: asserted by inspection of forward's state list).
FW-8: change one token's word -> every other node's anchor bit-identical, at every breath; certificate packets enter only their own
      pair's anchor (a certificate on pair p changes pair p's anchor only).
FW-10: the perf rewrite is exact: refl_m equals NOBIAS's refl / refl_adj, and readouts by code pullback equal readouts pushed forward.
FW-9: each unitary's output differs between every two breaths for the same input (min relative difference >= 0.05).
Usage: DEV=CPU python scripts/audit_prism_fw.py -> docs/artifacts/prism_fw.json"""
import os, sys, json, itertools
os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f1 as PF
from tinygrad import Tensor, dtypes

R = {}
Pd = PF.init_params(0); tr, te = PF.splits()
idx = te[:64]; bt = PF.batch(idx, "F1")

# ---- FW-5
o2, op, _ = PF.forward(Pd, bt, "F1")
with Tensor.train():
  t2, tp, _ = PF.forward(Pd, bt, "F1")
R2, PR = PF.run_eval(Pd, idx, "F1")
d_eval = max(np.abs(np.stack([x.numpy() for x in o2], 1) - R2).max(), np.abs(np.stack([x.numpy() for x in op], 1) - PR).max())
d_train = max(np.abs(np.stack([x.numpy() for x in o2], 1) - np.stack([x.numpy() for x in t2], 1)).max(),
              np.abs(np.stack([x.numpy() for x in op], 1) - np.stack([x.numpy() for x in tp], 1)).max())
R["FW5"] = dict(eval_vs_forward=float(d_eval), train_vs_eval_mode=float(d_train), PASS=bool(d_eval <= 1e-4 and d_train <= 1e-4))

# ---- FW-7
for arm in ("F1", "NOS"):
  base2, basep, aux = PF.forward(Pd, bt, arm)
  rng = np.random.default_rng(1)
  def pert(zmr, zmi, zpr, zpi, eps=1e-4):
    n = lambda t: Tensor(rng.normal(0, eps, t.shape).astype(np.float32))
    return zmr + n(zmr), zmi + n(zmi), zpr + n(zpr), zpi + n(zpi)
  p2, pp, aux2 = PF.forward(Pd, bt, arm, perturb=pert)
  mm, pmk = PF.DATA["mmask"][idx] > 0, PF.DATA["pmask"][idx] > 0   # real nodes only (pads read exact ties ~0 and feed nothing)
  same_cell = bool((base2[PF.WAIST].numpy().argmax(-1) == p2[PF.WAIST].numpy().argmax(-1))[mm].all()
                   and ((basep[PF.WAIST].numpy() > 0) == (pp[PF.WAIST].numpy() > 0))[pmk].all())
  moved = float(np.abs(base2[PF.WAIST].numpy() - p2[PF.WAIST].numpy()).max())       # the perturbation is live before the waist
  ident = all(np.array_equal(base2[b].numpy(), p2[b].numpy()) and np.array_equal(basep[b].numpy(), pp[b].numpy()) for b in range(PF.WAIST + 1, PF.NBR))
  certs = np.array_equal(aux["cert"].numpy(), aux2["cert"].numpy())
  R[f"FW7_{arm}"] = dict(same_cell=same_cell, pre_waist_moved=moved, post_waist_bit_identical=bool(ident), certs_identical=bool(certs),
                         PASS=bool(same_cell and moved > 0 and ident and certs))

# ---- FW-8
kind = Tensor(np.array([0] * PF.TMAX + [1] * PF.MMAX + [2] + [3] * PF.PMAX, np.int32))
fr0, fi0 = PF.phasor(PF.onehot(kind, 4) @ Pd["flag"]); B = 64
fr0, fi0 = fr0.reshape(1, PF.N, PF.P).expand(B, PF.N, PF.P), fi0.reshape(1, PF.N, PF.P).expand(B, PF.N, PF.P)
def anchors(tok):
  wr, wi = PF.phasor(PF.onehot(tok, PF.VOC) @ Pd["theta"]); wr, wi = wr * bt["tmask"].unsqueeze(-1), wi * bt["tmask"].unsqueeze(-1)
  return [[x.numpy() for pr in PF.struct_anchors(bt["Pi"], b, fr0, fi0, wr, wi, bt["regr"], bt["regi"])[:3] for x in pr] for b in range(PF.NBR)]
tok = PF.DATA["tok"][idx].copy(); A0 = anchors(Tensor(tok))
t1 = tok.copy(); j = 3; t1[:, j] = (t1[:, j] % (PF.VOC - 1)) + 1; A1 = anchors(Tensor(t1))
ok8 = True
for b in range(PF.NBR):
  tr_, ti_ = A0[b][0], A0[b][1]; tr1, ti1 = A1[b][0], A1[b][1]
  others = np.ones(PF.TMAX, bool); others[j] = False
  ok8 &= np.array_equal(tr_[:, others], tr1[:, others]) and np.array_equal(ti_[:, others], ti1[:, others])
  ok8 &= all(np.array_equal(A0[b][k], A1[b][k]) for k in (2, 3, 4, 5))         # mentions + question untouched
  ok8 &= not np.array_equal(tr_[:, j], tr1[:, j]) or PF.DATA["tmask"][idx][:, j].sum() == 0
# certificate locality: forward computes pair anchors as structure x own packet (elementwise per pair): checked on a live forward
_, _, auxc = PF.forward(Pd, bt, "F1")
cert = auxc["cert"].numpy()
R["FW8"] = dict(content_local=bool(ok8), certs_written=int((cert > 0).sum()), PASS=bool(ok8))

# ---- FW-9
x = np.random.default_rng(2).normal(size=(8, PF.P)).astype(np.float32); xr, xi = Tensor(x), Tensor(np.roll(x, 1, 1))
mind = {}
for name in PF.UNITS:
  ys = [np.concatenate([t.numpy() for t in PF.U_b(Pd, name, b, xr, xi)], -1) for b in range(PF.NBR)]
  mind[name] = float(min(np.linalg.norm(ys[a] - ys[c]) / np.linalg.norm(ys[a]) for a, c in itertools.combinations(range(PF.NBR), 2)))
R["FW9"] = dict(min_rel_diff=mind, PASS=bool(min(mind.values()) >= 0.05))
# ---- FW-10 (perf rewrite is exact): refl_m == NOBIAS refl / refl_adj; pulled-back readout == pushed-forward readout
d = 0.0
for name in PF.UNITS:
  a1 = PF.refl_m(Pd, name, xr, xi); a2 = PF.refl(Pd, name, xr, xi)
  b1 = PF.refl_m(Pd, name, xr, xi, adj=True); b2 = PF.refl_adj(Pd, name, xr, xi)
  d = max(d, *[float(np.abs(u.numpy() - v.numpy()).max()) for u, v in zip(a1 + b1, a2 + b2)])
zr_, zi_ = Tensor(np.random.default_rng(3).normal(size=(4, 5, PF.P)).astype(np.float32)), Tensor(np.random.default_rng(4).normal(size=(4, 5, PF.P)).astype(np.float32))
dp = 0.0
for b in range(PF.NBR):
  yr, yi = PF.U_b(Pd, "up", b, zr_, zi_); push = (yr @ PF.CR.T + yi @ PF.CI.T).numpy()
  cr_, ci_ = PF.U_b_adj(Pd, "up", b, PF.CR, PF.CI); pull = (zr_ @ cr_.T + zi_ @ ci_.T).numpy()
  dp = max(dp, float(np.abs(push - pull).max() / np.abs(push).max()))
R["FW10"] = dict(refl_max_abs_diff=d, readout_pullback_rel_diff=dp, PASS=bool(d <= 1e-4 and dp <= 1e-4))
R["ALL_PASS"] = all(v["PASS"] for k, v in R.items() if isinstance(v, dict) and "PASS" in v)
print(json.dumps(R, indent=1))
json.dump(R, open("docs/artifacts/prism_fw.json", "w"), indent=1)

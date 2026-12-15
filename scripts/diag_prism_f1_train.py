"""Prism Form 1 — TRAIN-ONLY optimization diagnostic (no test data touched). One fixed batch of 64 train problems:
initial loss components, per-parameter grad norms (vs the unit-norm clip), and the overfit curve at a given LR.
Envs: DG_LR (default 3e-4), DG_STEPS (default 300). Usage: DEV=PCI+AMD python scripts/diag_prism_f1_train.py"""
import os, sys, time
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f1 as PF
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.nn.optim import AdamW

LR = float(os.environ.get("DG_LR", "3e-4")); STEPS = int(os.environ.get("DG_STEPS", "300"))
tr, _ = PF.splits(); idx = np.random.default_rng(5).choice(tr, 64, replace=False); bt = PF.batch(idx); a = PF.pack(bt)
Pd = PF.init_params(0); params = list(Pd.values())
for t in params: t.requires_grad = True


def comps(o2, op, bt):
  r2t, r1t, mm, pl, pm = bt["r2"], bt["r1"], bt["mmask"], bt["plab"], bt["pmask"]
  out = []
  for b in range(PF.NBR):
    lg = o2[b]; lse = lg.exp().sum(-1).log()
    oh2 = PF.onehot(r2t.maximum(0), PF.C2 + 1); sub = PF.onehot(r1t.maximum(0), PF.C1) @ PF.SUB
    r1 = ((lse - (lg.exp() * sub).sum(-1).log()) * mm).sum() / mm.sum(); r2 = ((lse - (lg * oh2).sum(-1)) * mm).sum() / mm.sum()
    x = op[b]; bce = ((x.maximum(0) - x * pl + (1 + (-x.abs()).exp()).log()) * pm).sum() / pm.sum()
    out.append((float(r1.numpy()), float(r2.numpy()), float(bce.numpy())))
  return out


o2, op, _ = PF.forward(Pd, bt); c = comps(o2, op, bt)
print("init per breath (r1 CE, r2 CE, pair BCE):", [tuple(round(v, 3) for v in x) for x in c], flush=True)
print("chance: r1 ln(C1) =", round(np.log(PF.C1), 3), "r2 ln(C2+1) =", round(np.log(PF.C2 + 1), 3), "pair 0.693", flush=True)
with Tensor.train():
  lo = PF.loss_fn(*PF.forward(Pd, bt)[:2], bt); lo.backward()
gn = {k: float((t.grad ** 2).sum().sqrt().numpy()) for k, t in Pd.items()}
tot = float(np.sqrt(sum(v * v for v in gn.values())))
print("loss", float(lo.numpy()), "| total grad norm", round(tot, 4), "| clip coef", round(min(1.0, 1 / tot), 4), flush=True)
grp = {}
for k, v in gn.items(): g = k.split("_")[0] if k[:2] == "u" + k[1] and "_" in k else k; grp[g] = grp.get(g, 0) + v * v
print("grad norm by group:", {k: round(float(np.sqrt(v)), 5) for k, v in sorted(grp.items(), key=lambda x: -x[1])}, flush=True)
for t in params: t.grad = None
opt = AdamW(params, lr=LR, weight_decay=0.01)


@TinyJit
def step(*a):
  b_ = PF.unpack(a)
  with Tensor.train():
    opt.zero_grad(); l = PF.loss_fn(*PF.forward(Pd, b_)[:2], b_); l.backward()
    g = Tensor.stack(*[(t.grad ** 2).sum() for t in params]).sum().sqrt(); coef = (1.0 / (g + 1e-6)).minimum(1.0)
    for t in params: t.grad = t.grad * coef
    opt.step(); Tensor.realize(l); return l


t0 = time.time()
for s in range(1, STEPS + 1):
  l = float(step(*a).numpy())
  if s % 50 == 0 or s == 1: print(f"LR {LR} step {s} loss {l:.4f} ({(time.time() - t0) / s:.2f} s/step)", flush=True)
o2, op, _ = PF.forward(Pd, bt); c = comps(o2, op, bt)
print("after per breath:", [tuple(round(v, 3) for v in x) for x in c], flush=True)

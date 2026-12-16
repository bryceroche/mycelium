"""Sizing read for the weave (GPU, train only): the converged fit's objective trajectory at the run's settings (phase seed 3, P=1024,
C=0.001, full train), logged every 500 steps, to choose a cheaper witnessed stop. No test labels."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f0f as F
from tinygrad import Tensor, TinyJit
from tinygrad.nn.optim import Adam
Xtr, ytr, grp, Xte, yte = F.features(3, 1024); ncls = int(max(ytr.max(), yte.max())) + 1; C = 0.001; n, d = Xtr.shape
W = Tensor.zeros(d, ncls).contiguous().realize(); b = Tensor.zeros(ncls).contiguous().realize(); W.requires_grad = b.requires_grad = True
lr = Tensor([0.05]).contiguous().realize(); opt = Adam([W, b], lr=0.05); opt.lr = lr
Xt, Yt = Tensor(Xtr), Tensor(np.eye(ncls, dtype=np.float32)[ytr]); lam = 1.0 / (2 * C * n)
@TinyJit
def step():
  with Tensor.train():
    opt.zero_grad(); lg = Xt @ W + b; lo = (lg.logsumexp(-1) - (lg * Yt).sum(-1)).mean() + lam * (W * W).sum(); lo.backward(); opt.step(); return lo.realize()
t0 = time.time(); traj = []; prev = None
for k in range(1, 20001):
  lo = step()
  if k % 200 == 0:
    cur = float(lo.numpy())
    if prev is not None and cur > prev: lr.assign(lr * 0.5).realize()
    prev = cur
    if k % 500 == 0: traj.append((k, cur, round(time.time() - t0, 1))); print(k, round(cur, 6), round(time.time() - t0, 1), flush=True)
json.dump(traj, open("docs/artifacts/prism_f0f_convergence.json", "w"))

"""PRISM FORM 0f (docs/V3_PRISM_FORM0F_PREREG.md): the frozen-tile reader. Every feature (window word, sentence word, q flag, decade,
exact value) owns a FROZEN random unit phasor (P dims; phase seed P0F_PSEED). A mention = three RMS-normalised lanes (window words |
non-word features | own-sentence words) concatenated as [Re, Im] (6P reals). Readout: ONE linear map + bias to the round-1 classes,
softmax CE + L2 (lambda = 1 / (2 C n), sklearn's objective), trained full-batch with Adam in tinygrad. C chosen by 5-fold CV over TRAIN
problems (GroupKFold by problem) from the pinned grid. Envs: P0F_PSEED, P0F_P (1024), P0F_STEPS (600)."""
import os, sys, json, math, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.nn.optim import Adam

PSEED = int(os.environ.get("P0F_PSEED", "1")); P = int(os.environ.get("P0F_P", "1024")); STEPS = int(os.environ.get("P0F_STEPS", "600"))
GRID = (0.0003, 0.001, 0.003); TAG = os.environ.get("P0F_TAG", f"PRISM_F0F_P{P}_ps{PSEED}")


def features(pseed, P):
  from audit_context_headroom import feats, tr, te, Ytr, Yte
  FW = {i: feats(i, "BASE") for i in tr + te}; FS = {i: feats(i, "SENT") for i in tr + te}
  g = np.random.default_rng(pseed); ph = {}
  def code(k):
    if k not in ph: ph[k] = np.exp(1j * g.uniform(-np.pi, np.pi, P))
    return ph[k]
  keys = sorted({k for i in tr for m in range(len(FW[i])) for k in list(FW[i][m]) + [k for k in FS[i][m] if k.startswith("s:")]})
  for k in keys: code(k)                                      # codes drawn in a FIXED order (train keys, sorted)
  def lane(x, pred):
    v = np.zeros(P, complex)
    for k, n in x.items():
      if pred(k) and k in ph: v += n * ph[k]              # test-only features have no code (unseen): dropped
    r = np.sqrt((np.abs(v) ** 2).mean()); return v / r if r > 0 else v
  def enc(i, m):
    x = FW[i][m]; z = np.concatenate([lane(x, lambda k: k.startswith("w:")), lane(x, lambda k: not k.startswith("w:")),
                                      lane(FS[i][m], lambda k: k.startswith("s:"))])
    return np.concatenate([z.real, z.imag]).astype(np.float32)
  Xtr = np.stack([enc(i, m) for i in tr for m in range(len(FW[i]))]); Xte = np.stack([enc(i, m) for i in te for m in range(len(FW[i]))])
  grp = np.array([i for i in tr for _ in FW[i]])
  return Xtr, np.array(Ytr), grp, Xte, np.array(Yte)


def fit(X, y, C, ncls, steps=STEPS, seed=0):
  Tensor.manual_seed(seed); n, d = X.shape
  W = Tensor.zeros(d, ncls).contiguous().realize(); b = Tensor.zeros(ncls).contiguous().realize()
  W.requires_grad = b.requires_grad = True; opt = Adam([W, b], lr=0.01)
  Xt, Yt = Tensor(X), Tensor(np.eye(ncls, dtype=np.float32)[y]); lam = 1.0 / (2 * C * n)
  @TinyJit
  def step():
    with Tensor.train():
      opt.zero_grad(); lg = Xt @ W + b
      lo = (lg.logsumexp(-1) - (lg * Yt).sum(-1)).mean() + lam * (W * W).sum(); lo.backward(); opt.step(); return lo.realize()
  for _ in range(steps): lo = step()
  return W.detach().numpy(), b.detach().numpy(), float(lo.numpy())


def predict(Wb, X): return (X @ Wb[0] + Wb[1]).argmax(-1)


if __name__ == "__main__":
  from sklearn.model_selection import GroupKFold
  t0 = time.time(); Xtr, ytr, grp, Xte, yte = features(PSEED, P); ncls = int(max(ytr.max(), yte.max())) + 1
  print(f"[f0f] {TAG} features {Xtr.shape} {Xte.shape} ({time.time() - t0:.0f}s) | {Tensor.zeros(1).device}", flush=True)
  cv = {}
  for C in GRID:
    acc = []
    for a, b_ in GroupKFold(5).split(Xtr, ytr, grp):
      Wb = fit(Xtr[a], ytr[a], C, ncls); acc.append(float((predict(Wb, Xtr[b_]) == ytr[b_]).mean()))
    cv[C] = float(np.mean(acc)); print(f"[f0f] {TAG} C {C} cv {cv[C]:.4f}", flush=True)
  Cb = max(GRID, key=lambda c: (cv[c], -c)); Wb = fit(Xtr, ytr, Cb, ncls); ok = predict(Wb, Xte) == yte
  out = dict(tag=TAG, P=P, pseed=PSEED, C=Cb, cv=cv, train_loss=Wb[2], r1=float(ok.mean()), big=float(ok[yte == 51].mean()),
             rare=float(ok[yte != 51].mean()), n_test=int(len(yte)))
  json.dump(out, open(f".cache/{TAG}.json", "w"))
  print(f"[f0f] {TAG} FINAL C {Cb} | r1 {out['r1']:.4f} big {out['big']:.3f} rare {out['rare']:.3f} | train_loss {Wb[2]:.4f}", flush=True)

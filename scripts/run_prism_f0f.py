"""PRISM FORM 0f (docs/V3_PRISM_FORM0F_PREREG.md): the frozen-tile reader. Every feature (window word, sentence word, q flag, decade,
exact value) owns a FROZEN random unit phasor (P dims; phase seed P0F_PSEED). A mention = three RMS-normalised lanes (window words |
non-word features | own-sentence words) concatenated as [Re, Im] (6P reals). Readout: ONE linear map + bias to the round-1 classes,
softmax CE + L2 (lambda = 1 / (2 C n), sklearn's objective), trained full-batch with Adam in tinygrad. C chosen by 5-fold CV over TRAIN
problems (GroupKFold by problem) from the pinned grid. Envs: P0F_PSEED, P0F_P (1024).
Amendment A (12-16): fit to convergence (fit() below); C FIXED at 0.001 (P0F_FIXC=1, default) = the train-only CV choice in all three
prior CV runs (exploration seed, phase seeds 1 and 2); P0F_FIXC=0 restores the CV grid."""
import os, sys, json, math, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.nn.optim import Adam

PSEED = int(os.environ.get("P0F_PSEED", "3")); P = int(os.environ.get("P0F_P", "1024"))
GRID = (0.0003, 0.001, 0.003); TAG = os.environ.get("P0F_TAG", f"PRISM_F0F_A_P{P}_ps{PSEED}")


def features(pseed, P):
  from audit_context_headroom import feats, tr, te, Ytr, Yte
  FW = {i: feats(i, "BASE") for i in tr + te}; FS = {i: feats(i, "SENT") for i in tr + te}
  g = np.random.default_rng(pseed); ph = {}
  def code(k):
    if k not in ph: ph[k] = np.exp(1j * g.uniform(-np.pi, np.pi, P))
    return ph[k]
  keys = sorted({k for i in tr for m in range(len(FW[i])) for k in list(FW[i][m]) + [k for k in FS[i][m] if k.startswith("s:")]})
  for k in keys: code(k)                                      # codes drawn in a FIXED order (train keys, sorted)
  KNOT = os.environ.get("P0F_KNOT", "0")                      # V3_PRISM_KNOTS: "1" = one knot lane (F2K); "2" = OVER-UNDER and
  if KNOT in ("1", "2"):                                       # CROSSING on two lanes (F2X, Amendment B); "3" = F2B; "0" = off
    import prism_knots as PK
    from audit_context_headroom import rows
    KR = {i: PK.knot_feats(rows[i]) for i in tr + te}
    if KNOT == "1": KL = [{i: [{"k|" + k: n for k, n in {**a, **c}.items()} for a, c in zip(*KR[i])] for i in KR}]
    else: KL = [{i: [{"k|" + k: n for k, n in a.items()} for a in KR[i][0]] for i in KR},
                {i: [{"c|" + k: n for k, n in c.items()} for c in KR[i][1]] for i in KR}]
    for L in KL:
      for k in sorted({k for i in tr for x in L[i] for k in x}): code(k)          # drawn AFTER the base codes: base lanes unchanged
  elif KNOT == "3":                                            # V3_PRISM_BIND (F2B): roles on their own planes, ONE code per word
    import prism_knots as PK                                   # (the window lane's w: code, shared by every role); no role x word key
    from audit_context_headroom import rows
    KR = {i: PK.knot_feats(rows[i]) for i in tr + te}; FLAGS = ("none", "far")
    def split(a, c):
      g = {n: {} for n in ("L", "R", "XL", "XR", "SH", "TR")}
      def add(lane, k, n): g[lane][k] = g[lane].get(k, 0) + n
      for k, n in a.items():
        if k[:3] in ("wl:", "wr:"): add("L" if k[1] == "l" else "R", "w:" + k[3:], n); add("SH", "w:" + k[3:], n)
        elif k.endswith(":#"): add("TR", "t|" + k, n)                            # number adjacency (no word in it)
      for k, n in c.items():
        if k[:3] in ("xl:", "xr:") and k[3:] not in FLAGS:
          add("XL" if k[1] == "l" else "XR", "w:" + k[3:], n); add("SH", "w:" + k[3:], n)
        else: add("TR", "t|" + k, n)                                              # bridge phrase keys, decades, unit match, flags
      return [g[n] for n in ("L", "R", "XL", "XR", "SH", "TR")]
    G = {i: [split(a, c) for a, c in zip(*KR[i])] for i in KR}
    KL = [{i: [x[j] for x in G[i]] for i in G} for j in range(6)]
    for k in sorted({k for i in tr for x in G[i] for d in x for k in d}): code(k)  # only missing words / TR keys are new
  else: KL = []
  def lane(x, pred):
    v = np.zeros(P, complex)
    for k, n in x.items():
      if pred(k) and k in ph: v += n * ph[k]              # test-only features have no code (unseen): dropped
    r = np.sqrt((np.abs(v) ** 2).mean()); return v / r if r > 0 else v
  def enc(i, m):
    x = FW[i][m]; z = np.concatenate([lane(x, lambda k: k.startswith("w:")), lane(x, lambda k: not k.startswith("w:")),
                                      lane(FS[i][m], lambda k: k.startswith("s:"))]
                                     + [lane(L[i][m], lambda k: True) for L in KL])
    return np.concatenate([z.real, z.imag]).astype(np.float32)
  Xtr = np.stack([enc(i, m) for i in tr for m in range(len(FW[i]))]); Xte = np.stack([enc(i, m) for i in te for m in range(len(FW[i]))])
  grp = np.array([i for i in tr for _ in FW[i]])
  return Xtr, np.array(Ytr), grp, Xte, np.array(Yte)


def fit(X, y, C, ncls, steps=None, seed=0, tol=1e-6, max_steps=20000, check=200):
  """Amendment A (12-16): train to CONVERGENCE, not a step count. Full-batch Adam, lr 0.05 halved whenever the objective rises
  between checks; stop when the relative objective change over `check` steps < tol (or max_steps). `steps` (legacy) forces a count."""
  Tensor.manual_seed(seed); n, d = X.shape
  W = Tensor.zeros(d, ncls).contiguous().realize(); b = Tensor.zeros(ncls).contiguous().realize()
  W.requires_grad = b.requires_grad = True; lr = Tensor([0.05]).contiguous().realize(); opt = Adam([W, b], lr=0.05)
  opt.lr = lr
  Xt, Yt = Tensor(X), Tensor(np.eye(ncls, dtype=np.float32)[y]); lam = 1.0 / (2 * C * n)
  @TinyJit
  def step():
    with Tensor.train():
      opt.zero_grad(); lg = Xt @ W + b
      lo = (lg.logsumexp(-1) - (lg * Yt).sum(-1)).mean() + lam * (W * W).sum(); lo.backward(); opt.step(); return lo.realize()
  prev, k = None, 0
  for k in range(1, (steps or max_steps) + 1):
    lo = step()
    if steps is None and k % check == 0:
      cur = float(lo.numpy())
      if prev is not None:
        if cur > prev: lr.assign(lr * 0.5).realize()
        elif (prev - cur) / max(abs(prev), 1e-12) < tol: break
      prev = cur
  return W.detach().numpy(), b.detach().numpy(), float(lo.numpy())


def predict(Wb, X): return (X @ Wb[0] + Wb[1]).argmax(-1)


if __name__ == "__main__":
  from sklearn.model_selection import GroupKFold
  t0 = time.time(); Xtr, ytr, grp, Xte, yte = features(PSEED, P); ncls = int(max(ytr.max(), yte.max())) + 1
  print(f"[f0f] {TAG} features {Xtr.shape} {Xte.shape} ({time.time() - t0:.0f}s) | {Tensor.zeros(1).device}", flush=True)
  cv = {}
  for C in (GRID if os.environ.get("P0F_FIXC", "1") == "0" else ()):
    acc = []
    for a, b_ in GroupKFold(5).split(Xtr, ytr, grp):
      Wb = fit(Xtr[a], ytr[a], C, ncls); acc.append(float((predict(Wb, Xtr[b_]) == ytr[b_]).mean()))
    cv[C] = float(np.mean(acc)); print(f"[f0f] {TAG} C {C} cv {cv[C]:.4f}", flush=True)
  Cb = max(GRID, key=lambda c: (cv[c], -c)) if cv else 0.001; Wb = fit(Xtr, ytr, Cb, ncls); ok = predict(Wb, Xte) == yte
  out = dict(tag=TAG, P=P, pseed=PSEED, C=Cb, cv=cv, train_loss=Wb[2], r1=float(ok.mean()), big=float(ok[yte == 51].mean()),
             rare=float(ok[yte != 51].mean()), n_test=int(len(yte)))
  json.dump(out, open(f".cache/{TAG}.json", "w"))
  print(f"[f0f] {TAG} FINAL C {Cb} | r1 {out['r1']:.4f} big {out['big']:.3f} rare {out['rare']:.3f} | train_loss {Wb[2]:.4f}", flush=True)

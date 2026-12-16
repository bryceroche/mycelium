"""PRISM FORM 0 — the smallest canonical reader (docs/V3_PRISM_FORM0_PREREG.md). One breath: a mention's +-6 words bound to their
prime offset stamps, bundled, bound with its 12-digit register through one Householder unitary (RMS: radius kept), read out against
the frozen round-2 codes by code pullback. Loss: round-2 CE + round-1 (subtree) CE. Arms (P0_ARM): F0 | DLIN (dense linear readout:
measurement control, never built forward). Envs: P0_SEED, P0_TAG, P0_NOEVAL. Reuses run_prism_f1's data, codes and primitives."""
import os, sys, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.nn.optim import AdamW
import run_prism_f1 as PF
from run_prism_f1 import cmul, phasor, onehot, rms, refl_m, stamp, CR, CI, SUB, C2, C1, VOC, P, KREF, TMAX, MMAX

ARM = os.environ.get("P0_ARM", "F0"); SEED = int(os.environ.get("P0_SEED", "0")); assert ARM in ("F0", "DLIN")
ENC = os.environ.get("P0_ENC", "BIND"); assert ENC in ("BIND", "ADD", "BAG")
# Form 0b (docs/V3_PRISM_FORM0B_PREREG.md): ADD = the register enters as an ADDED lane (bundle), not bound to the context;
# BAG = ADD + words bundled WITHOUT their offset stamps. BIND = Form 0 as banked.
PRIOR = os.environ.get("P0_PRIOR", "0") == "1"; DROP = float(os.environ.get("P0_DROP", "0"))
# Form 0c (docs/V3_PRISM_FORM0C_PREREG.md): PRIOR = a FIXED train log-frequency prior over round-2 colors added to the logits (counted,
# never learned); DROP = word dropout in the window at TRAIN only (the constitution: regularize the reader). Bundles are rms'd: no rescale.
_V0C = ("PRIOR" if PRIOR else "") + (f"DROP{int(DROP * 100)}" if DROP > 0 else "")
TAG = os.environ.get("P0_TAG", f"PRISM_F0C_{ENC}_{_V0C}_{ARM}_s{SEED}" if _V0C else
                     (f"PRISM_F0_{ARM}_s{SEED}" if ENC == "BIND" else f"PRISM_F0B_{ENC}_{ARM}_s{SEED}"))


def _log_prior():
  D = PF.DATA; tr = np.array(PF.splits()[0]); r2 = D["r2"][tr][D["mmask"][tr] > 0]; r2 = r2[r2 >= 0]
  c = np.bincount(r2, minlength=C2 + 1).astype(np.float64) + 1.0
  return Tensor(np.log(c / c.sum()).astype(np.float32))


LOGP = _log_prior() if PRIOR else None
BATCH, LR, EMA_D, CAP = 64, 1e-2, 0.999, 20000


def init_params(seed):
  Tensor.manual_seed(seed); u = lambda *s: Tensor.uniform(*s, low=-math.pi, high=math.pi)
  Pd = {"theta": u(VOC, P), "log_tau": Tensor([math.log(10.0)])}
  units = ("uv",) if ARM == "DLIN" else ("uv", "up")             # DLIN has no frozen-code readout unitary (no unused params)
  for n in units:
    Pd[f"{n}_vr"], Pd[f"{n}_vi"], Pd[f"{n}_al"] = Tensor.randn(KREF, P), Tensor.randn(KREF, P), u(P)
  if ARM == "DLIN": Pd["W"] = Tensor.normal(2 * P, C2 + 1, mean=0.0, std=1.0 / math.sqrt(2 * P)); del Pd["log_tau"]
  Tensor.realize(*Pd.values())
  for n in units:
    vr, vi = Pd.pop(f"{n}_vr"), Pd.pop(f"{n}_vi")
    for j in range(KREF): Pd[f"{n}_vr{j}"], Pd[f"{n}_vi{j}"] = vr[j].contiguous().realize(), vi[j].contiguous().realize()
  return Pd


def forward(Pd, bt):
  tok, tmask, offo, regr, regi = bt["tok"], bt["tmask"], bt["offo"], bt["regr"], bt["regi"]; B = tok.shape[0]
  wr, wi = phasor(onehot(tok, VOC) @ Pd["theta"]); wr, wi = wr * tmask.unsqueeze(-1), wi * tmask.unsqueeze(-1)
  mr, mi = Tensor.zeros(B, MMAX, P), Tensor.zeros(B, MMAX, P)
  for o in range(13):
    A = offo[:, o]
    if ENC == "BAG": mr, mi = mr + A @ wr, mi + A @ wi                 # no offset stamp: a bag of word phases
    else: xr, xi = cmul(A @ wr, A @ wi, *stamp(7 + o)); mr, mi = mr + xr, mi + xi
  ur, ui = refl_m(Pd, "uv", *rms(mr, mi))
  if ENC == "BIND": zr, zi = rms(*cmul(regr, regi, ur, ui))            # Form 0: register x context (a conjunction)
  else: zr, zi = rms(ur + regr, ui + regi)                             # Form 0b: register + context (independent evidence)
  if ARM == "DLIN": lg = zr.cat(zi, dim=-1) @ Pd["W"]
  else:
    tau = Pd["log_tau"].exp(); cpr, cpi = refl_m(Pd, "up", CR, CI, adj=True)
    lg = (zr @ cpr.T + zi @ cpi.T) * (tau / P)                         # (B, M, C2+1)
  return lg + LOGP if PRIOR else lg


def loss_fn(lg, bt):
  r2t, r1t, mm = bt["r2"], bt["r1"], bt["mmask"]
  r2ok = mm * (r2t >= 0).cast(dtypes.float); r1ok = mm * (r1t >= 0).cast(dtypes.float)
  m = lg.max(-1, keepdim=True).detach(); lse = (lg - m).exp().sum(-1).log() + m.squeeze(-1)
  sub = onehot(r1t.maximum(0), C1) @ SUB; num1 = ((lg - m).exp() * sub).sum(-1).maximum(1e-30).log() + m.squeeze(-1)
  num2 = (lg * onehot(r2t.maximum(0), C2 + 1)).sum(-1)
  return ((lse - num2) * r2ok).sum() / r2ok.sum().maximum(1) + ((lse - num1) * r1ok).sum() / r1ok.sum().maximum(1)


def run_eval(Pd, idx):
  @TinyJit
  def f(*a): return forward(Pd, PF.unpack(a)).realize()
  out = []
  for s in range(0, len(idx), PF.EVAL_B):
    ch = list(idx[s:s + PF.EVAL_B]); full = ch + [ch[k % len(ch)] for k in range(PF.EVAL_B - len(ch))]
    out.append(f(*PF.pack(PF.batch(np.array(full), "F1"))).numpy()[:len(ch)])
  return np.concatenate(out)


def metrics(idx, R2):
  """Form 1's metric code (PF.metrics) on a one-breath logit tensor, tiled to 6 breaths; reports breath 1."""
  m = PF.metrics(idx, np.repeat(R2[:, None], PF.NBR, 1), np.zeros((len(idx), PF.NBR, PF.PMAX), np.float32))
  return dict(r1=m["r1_b1"], r2=m["r2_b1"])


if __name__ == "__main__":
  tr, te = PF.splits(); Pd = init_params(SEED); params = list(Pd.values())
  for t in params: t.requires_grad = True
  opt = AdamW(params, lr=LR, weight_decay=0.01); npar = sum(int(np.prod(t.shape)) for t in params)
  E = {k: v.detach().contiguous().realize() for k, v in Pd.items()}

  @TinyJit
  def step_fn(*a):
    bt = PF.unpack(a)
    with Tensor.train():
      opt.zero_grad(); lo = loss_fn(forward(Pd, bt), bt); lo.backward()
      gn = Tensor.stack(*[(t.grad ** 2).sum() for t in params]).sum().sqrt(); coef = (1.0 / (gn + 1e-6)).minimum(1.0)
      ok = lo.isfinite()
      for t in params: t.grad = ok.where(t.grad * coef, 0.0)
      opt.step()
      for k in Pd: E[k].assign(E[k] * EMA_D + Pd[k].detach() * (1 - EMA_D))
      Tensor.realize(lo, *E.values()); return lo

  rng = np.random.default_rng(SEED); print(f"[f0] {TAG} | params {npar} | {Tensor.zeros(1).device}", flush=True)
  t0 = time.time(); ema_l = None; hist = {}; stop = CAP
  for step in range(1, CAP + 1):
    bt = PF.batch(rng.choice(tr, BATCH), "F1")
    if DROP > 0: bt["tmask"] = bt["tmask"] * Tensor((rng.random(bt["tmask"].shape) >= DROP).astype(np.float32))
    lo = float(step_fn(*PF.pack(bt)).numpy())
    ema_l = lo if ema_l is None else ema_l + (lo - ema_l) * (1 - 0.5 ** (1 / 200)); hist[step] = ema_l
    if step % 500 == 0:
      print(f"[f0] {TAG} step {step} loss {lo:.4f} ema {ema_l:.4f} ({(time.time() - t0) / step:.3f} s/step)", flush=True)
      if step >= 1500 and ema_l <= 0.95 * hist[500] and (hist[step - 1000] - ema_l) / hist[step - 1000] < 0.01: stop = step
    if step >= stop: break
  if os.environ.get("P0_NOEVAL") == "1": print(f"[f0] {TAG} NOEVAL {step} ema {ema_l:.4f}", flush=True); sys.exit(0)
  for k in Pd: Pd[k], E[k] = E[k], Pd[k]
  R2E = run_eval(Pd, te); np.save(f".cache/{TAG}_R2.npy", R2E.astype(np.float16)); M = metrics(te, R2E)   # test logits (EMA) for the error census
  for k in Pd: Pd[k], E[k] = E[k], Pd[k]
  Mr = metrics(te, run_eval(Pd, te))
  out = dict(tag=TAG, arm=ARM, enc=ENC, prior=PRIOR, drop=DROP, seed=SEED, steps=step, params=npar, train_ema_loss=ema_l, prior_loss=5.625, **M, raw=Mr)
  json.dump(out, open(f".cache/{TAG}.json", "w"))
  print(f"[f0] {TAG} FINAL steps {step} train_ema {ema_l:.4f} (prior 5.625) | r1 {M['r1']:.4f} r2 {M['r2']:.4f} | raw r1 {Mr['r1']:.4f}", flush=True)

"""PRISM FORM 0e (docs/V3_PRISM_FORM0E_PREREG.md): Bryce's gut 12-15 'caching'. The Tree as a literal cache: logits = reader + the
counted NB-LOCAL round-2 log posterior (.cache/prism_f0e_cache.npy; leave-one-problem-out on train, full counts on test). The reader
learns the RESIDUAL. The fixed prior is dropped (the cache carries it once). P0E_ARM: CACHE (frozen-code reader) | DLIN (measurement
control). Built on run_prism_f0d (LANES=0, CODES=RAND).
--- below: the Form 0d docstring ---
PRISM FORM 0d (docs/V3_PRISM_FORM0D_PREREG.md): Bryce's gut 12-15, 'I know how to navigate to her house but I don't know the name
of the street.' Base = the best Form 0c arm (ADD encoder, fixed log prior, 40% word dropout, frozen-code readout). Two halves:
  MAP fix   P0D_LANES=1 : two-lane encoder: rms(offset-stamped word bundle) + rms(pooled word bag), bundled.
  NAME fix  P0D_CODES=ZIP  : round-2 codes = rms(parent round-1 phasor + child phasor) (zip codes: siblings share a prefix; frozen).
            P0D_CODES=TREE : the zip codes shrunk toward Welford centroids of the reader's own readout states w = U_p z per class:
                             code_k = rms((KAPPA*zip_k + n_k*mean_k) / (KAPPA + n_k)). Online during training (count-capped Welford,
                             no gradient); REBUILT exactly from a full train pass with the scoring weights before each eval
                             (eval reads a frozen Tree).
  P0D_CODES=RAND = the Form 0c random codes (pullback readout).
Envs: P0D_LANES, P0D_CODES, P0D_SEED, P0D_TAG."""
import os, sys, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.nn.optim import AdamW
import run_prism_f1 as PF
from run_prism_f1 import cmul, phasor, onehot, rms, refl_m, stamp, CR, CI, SUB, C2, C1, VOC, P, KREF, MMAX

LANES, CODES = False, "RAND"
ARM = os.environ.get("P0E_ARM", "CACHE"); assert ARM in ("CACHE", "DLIN"); SEED = int(os.environ.get("P0E_SEED", "0"))
TAG = os.environ.get("P0E_TAG", f"PRISM_F0E_{ARM}_s{SEED}")
CACHE = np.load(".cache/prism_f0e_cache.npy")
KEYS = PF.KEYS + ("cache",)
def pack(bt): return [bt[k] for k in KEYS]
def unpack(a): return dict(zip(KEYS, a))
def batch(idx):
  bt = PF.batch(idx, "F1"); bt["cache"] = Tensor(np.ascontiguousarray(CACHE[idx])); return bt
BATCH, LR, EMA_D, CAP, DROP, KAPPA, NCAP = 64, 1e-2, 0.999, 20000, 0.4, 50.0, 2000.0


def _log_prior():
  D = PF.DATA; tr = np.array(PF.splits()[0]); r2 = D["r2"][tr][D["mmask"][tr] > 0]; r2 = r2[r2 >= 0]
  c = np.bincount(r2, minlength=C2 + 1).astype(np.float64) + 1.0
  return Tensor(np.log(c / c.sum()).astype(np.float32))


LOGP = _log_prior()


def _zip_codes():
  g = np.random.default_rng(20261216); par = g.uniform(-math.pi, math.pi, (C1, P)); ch = g.uniform(-math.pi, math.pi, (C2 + 1, P))
  S = PF.DATA["SUB"]; z = np.exp(1j * ch).astype(np.complex128)
  for c in range(C2 + 1):
    p = np.nonzero(S[:, c])[0]
    if len(p): z[c] = z[c] + np.exp(1j * par[p[0]])
  z = z / np.sqrt((np.abs(z) ** 2).mean(-1, keepdims=True))
  return z.real.astype(np.float32), z.imag.astype(np.float32)


ZR, ZI = _zip_codes()
if CODES == "ZIP": CR, CI = Tensor(ZR), Tensor(ZI)
TR_ = {"MR": Tensor(ZR).contiguous().realize(), "MI": Tensor(ZI).contiguous().realize(), "N": Tensor.zeros(C2 + 1).contiguous().realize()}


def init_params(seed):
  Tensor.manual_seed(seed); u = lambda *s: Tensor.uniform(*s, low=-math.pi, high=math.pi)
  Pd = {"theta": u(VOC, P), "log_tau": Tensor([math.log(10.0)])}
  if ARM == "DLIN": Pd["W"] = Tensor.normal(2 * P, C2 + 1, mean=0.0, std=1.0 / math.sqrt(2 * P)); del Pd["log_tau"]
  units = ("uv",) if ARM == "DLIN" else ("uv", "up")
  for n in units:
    Pd[f"{n}_vr"], Pd[f"{n}_vi"], Pd[f"{n}_al"] = Tensor.randn(KREF, P), Tensor.randn(KREF, P), u(P)
  Tensor.realize(*Pd.values())
  for n in units:
    vr, vi = Pd.pop(f"{n}_vr"), Pd.pop(f"{n}_vi")
    for j in range(KREF): Pd[f"{n}_vr{j}"], Pd[f"{n}_vi{j}"] = vr[j].contiguous().realize(), vi[j].contiguous().realize()
  return Pd


def tree_codes():
  n = TR_["N"].unsqueeze(-1); zr, zi = Tensor(ZR), Tensor(ZI)
  return rms((zr * KAPPA + TR_["MR"] * n) / (n + KAPPA), (zi * KAPPA + TR_["MI"] * n) / (n + KAPPA))


def forward(Pd, bt):
  """-> logits (B, M, C2+1), readout state w = U_p z (B, M, P) x2 (TREE) or z (else)."""
  tok, tmask, offo, regr, regi = bt["tok"], bt["tmask"], bt["offo"], bt["regr"], bt["regi"]; B = tok.shape[0]
  wr, wi = phasor(onehot(tok, VOC) @ Pd["theta"]); wr, wi = wr * tmask.unsqueeze(-1), wi * tmask.unsqueeze(-1)
  mr, mi = Tensor.zeros(B, MMAX, P), Tensor.zeros(B, MMAX, P); br, bi = Tensor.zeros(B, MMAX, P), Tensor.zeros(B, MMAX, P)
  for o in range(13):
    A = offo[:, o]; ar, ai = A @ wr, A @ wi; xr, xi = cmul(ar, ai, *stamp(7 + o)); mr, mi = mr + xr, mi + xi
    if LANES: br, bi = br + ar, bi + ai
  mr, mi = rms(mr, mi)
  if LANES: b2r, b2i = rms(br, bi); mr, mi = rms(mr + b2r, mi + b2i)    # two lanes: stamped (fine) + pooled bag (coarse), bundled
  ur, ui = refl_m(Pd, "uv", mr, mi); zr, zi = rms(ur + regr, ui + regi)
  if ARM == "DLIN": return zr.cat(zi, dim=-1) @ Pd["W"] + bt["cache"], zr, zi
  tau = Pd["log_tau"].exp()
  if CODES == "TREE":
    sr, si = refl_m(Pd, "up", zr, zi); cr, ci = tree_codes()
    return (sr @ cr.detach().T + si @ ci.detach().T) * (tau / P) + LOGP, sr, si
  cpr, cpi = refl_m(Pd, "up", CR, CI, adj=True)
  return (zr @ cpr.T + zi @ cpi.T) * (tau / P) + bt["cache"], zr, zi


def class_sums(sr, si, bt):
  ok = bt["mmask"] * (bt["r2"] >= 0).cast(dtypes.float)
  Oh = (onehot(bt["r2"].maximum(0), C2 + 1) * ok.unsqueeze(-1)).reshape(-1, C2 + 1)
  return Oh.T @ sr.reshape(-1, P), Oh.T @ si.reshape(-1, P), Oh.sum(0)


def welford_update(sr, si, bt):
  Sr, Si, cnt = class_sums(sr.detach(), si.detach(), bt); n = TR_["N"]; d = (n + cnt).maximum(1.0).unsqueeze(-1)
  TR_["MR"].assign(TR_["MR"] + (Sr - TR_["MR"] * cnt.unsqueeze(-1)) / d); TR_["MI"].assign(TR_["MI"] + (Si - TR_["MI"] * cnt.unsqueeze(-1)) / d)
  TR_["N"].assign((n + cnt).minimum(NCAP))


loss_fn = None


def _loss(lg, bt):
  r2t, r1t, mm = bt["r2"], bt["r1"], bt["mmask"]
  r2ok = mm * (r2t >= 0).cast(dtypes.float); r1ok = mm * (r1t >= 0).cast(dtypes.float)
  m = lg.max(-1, keepdim=True).detach(); lse = (lg - m).exp().sum(-1).log() + m.squeeze(-1)
  sub = onehot(r1t.maximum(0), C1) @ SUB; num1 = ((lg - m).exp() * sub).sum(-1).maximum(1e-30).log() + m.squeeze(-1)
  num2 = (lg * onehot(r2t.maximum(0), C2 + 1)).sum(-1)
  return ((lse - num2) * r2ok).sum() / r2ok.sum().maximum(1) + ((lse - num1) * r1ok).sum() / r1ok.sum().maximum(1)
loss_fn = _loss


def _chunks(idx):
  for s in range(0, len(idx), PF.EVAL_B):
    ch = list(idx[s:s + PF.EVAL_B]); yield ch, ch + [ch[k % len(ch)] for k in range(PF.EVAL_B - len(ch))]


def rebuild_tree(Pd, tr):
  """Exact class means of w over the full train split with the CURRENT weights (no dropout) -> frozen Tree (N = true counts)."""
  @TinyJit
  def f(*a):
    bt = unpack(a); _, sr, si = forward(Pd, bt); return Tensor.stack(*class_sums(sr, si, bt)[:2]).realize(), class_sums(sr, si, bt)[2].realize()
  Sr = np.zeros((C2 + 1, P)); Si = np.zeros((C2 + 1, P)); Nn = np.zeros(C2 + 1)
  for ch, full in _chunks(tr):
    w = np.ones(PF.EVAL_B); w[len(ch):] = 0                              # padded rows (repeats) are masked out
    bt = batch(np.array(full)); bt["mmask"] = bt["mmask"] * Tensor(w[:, None].astype(np.float32))
    a, c = f(*pack(bt)); a = a.numpy(); Sr += a[0]; Si += a[1]; Nn += c.numpy()
  TR_["MR"].assign(Tensor((Sr / np.maximum(Nn, 1)[:, None]).astype(np.float32))).realize()
  TR_["MI"].assign(Tensor((Si / np.maximum(Nn, 1)[:, None]).astype(np.float32))).realize()
  TR_["N"].assign(Tensor(Nn.astype(np.float32))).realize()
  return Sr, Si, Nn


def run_eval(Pd, idx):
  @TinyJit
  def f(*a): return forward(Pd, unpack(a))[0].realize()
  return np.concatenate([f(*pack(batch(np.array(full)))).numpy()[:len(ch)] for ch, full in _chunks(idx)])


def metrics(idx, R2):
  m = PF.metrics(idx, np.repeat(R2[:, None], PF.NBR, 1), np.zeros((len(idx), PF.NBR, PF.PMAX), np.float32))
  return dict(r1=m["r1_b1"], r2=m["r2_b1"])


if __name__ == "__main__":
  tr, te = PF.splits(); Pd = init_params(SEED); params = list(Pd.values())
  for t in params: t.requires_grad = True
  opt = AdamW(params, lr=LR, weight_decay=0.01); npar = sum(int(np.prod(t.shape)) for t in params)
  E = {k: v.detach().contiguous().realize() for k, v in Pd.items()}

  @TinyJit
  def step_fn(*a):
    bt = unpack(a)
    with Tensor.train():
      opt.zero_grad(); lg, sr, si = forward(Pd, bt); lo = loss_fn(lg, bt); lo.backward()
      gn = Tensor.stack(*[(t.grad ** 2).sum() for t in params]).sum().sqrt(); coef = (1.0 / (gn + 1e-6)).minimum(1.0)
      ok = lo.isfinite()
      for t in params: t.grad = ok.where(t.grad * coef, 0.0)
      opt.step()
      for k in Pd: E[k].assign(E[k] * EMA_D + Pd[k].detach() * (1 - EMA_D))
      if CODES == "TREE": welford_update(sr, si, bt)
      Tensor.realize(lo, *E.values(), *TR_.values()); return lo

  rng = np.random.default_rng(SEED); print(f"[f0e] {TAG} | params {npar} | {Tensor.zeros(1).device}", flush=True)
  t0 = time.time(); ema_l = None; hist = {}; stop = CAP
  for step in range(1, CAP + 1):
    bt = batch(rng.choice(tr, BATCH))
    bt["tmask"] = bt["tmask"] * Tensor((rng.random(bt["tmask"].shape) >= DROP).astype(np.float32))
    lo = float(step_fn(*pack(bt)).numpy())
    ema_l = lo if ema_l is None else ema_l + (lo - ema_l) * (1 - 0.5 ** (1 / 200)); hist[step] = ema_l
    if step % 500 == 0:
      print(f"[f0e] {TAG} step {step} loss {lo:.4f} ema {ema_l:.4f} ({(time.time() - t0) / step:.3f} s/step)", flush=True)
      if step >= 1500 and ema_l <= 0.95 * hist[500] and (hist[step - 1000] - ema_l) / hist[step - 1000] < 0.01: stop = step
    if step >= stop: break
  res = {}
  for name in ("ema", "raw"):
    if name == "ema":
      for k in Pd: Pd[k], E[k] = E[k], Pd[k]
    if CODES == "TREE": rebuild_tree(Pd, tr)
    R2 = run_eval(Pd, te); res[name] = metrics(te, R2)
    if name == "ema": np.save(f".cache/{TAG}_R2.npy", R2.astype(np.float16))
    if name == "ema":
      for k in Pd: Pd[k], E[k] = E[k], Pd[k]
  M = res["ema"]
  out = dict(tag=TAG, arm=ARM, seed=SEED, steps=step, params=npar, train_ema_loss=ema_l, **M, raw=res["raw"])
  json.dump(out, open(f".cache/{TAG}.json", "w"))
  print(f"[f0e] {TAG} FINAL steps {step} train_ema {ema_l:.4f} | r1 {M['r1']:.4f} r2 {M['r2']:.4f} | raw r1 {res['raw']['r1']:.4f}", flush=True)

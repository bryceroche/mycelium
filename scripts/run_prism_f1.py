"""PRISM FORM 1 — the relational reader (docs/V3_PRISM_FORM1_PREREG.md, Amendments A-G). tinygrad; reuses NOBIAS's primitives.
Canonical: no MLP, no RoPE, no residual stream, no dot-product attention, no dense matrix. Learned: word / kind / certificate /
role phases, Householder unitaries, tau. Frozen: digit + decade codes (D1), round-2 color codes + kappa (E3), the one prime-stamp
table (C2: slots 0-6 breath, 7-19 token offsets -6..+6).
Per breath b (0..5) on the hexagon U, UM, M, MS, S, SU:
  anchors      = unit(S_b @ kind flags)  x  local content            (F1: the prism carries structure only)
  U  (open b in 0,1,5): token -> mention  sum_o (Off_o @ tok) * stamp[7+o]  +  question -> mention  q * qrole
  M  (open b in 1,2,3): mention -> pair   sum of members * mrole
  S  (open b in 3,4,5): pair -> mention   members' pairs * conj(mrole); pair anchors carry certificates x their breath stamp
  update       = unit(anchor * U_b(rms(messages))) for a node with an open incoming family; else it keeps its state (E2)
  U_b(x)       = conj(s_b) * U(s_b * x): every unitary in the frame of the breath's prime stamp (G1)
  readouts     = tau Re<U_b(z), frozen code>/P (round-2 colors per mention; kappa for pair wiring)
  waist        = after breath 3 (b=2): mentions snap to U_b^H code_argmax, pairs to U_b^H(+-kappa), straight-through (A2)
  S corners    = commit one pair from the previous breath's readout; Juliet writes the exact consequences (E1)
Loss: breaths 1-3 round 1 (subtree sum of round-2), 4-6 round 2; pair BCE every breath; no answer loss.
Arms (PF_ARM): F1 | PLACEBO (token -> mention edges routed to a deranged mention) | NOS (no commits / certificates).
Envs: PF_SEED, PF_STEPS (0 = smoke: the B2 plateau rule), PF_TAG.
"""
import os, sys, json, math, time
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.nn.optim import AdamW
import run_rel_dsl_pure as NB_                                # NOBIAS primitives (P, KREF, refl, refl_adj, cmul, unit, phasor)
from run_rel_dsl_pure import cmul, unit, phasor, onehot, refl, refl_adj, KREF
from mycelium.wave_v3.pure_bt import prime_stamp_angles

P = NB_.P; NBR = 6
ARM = os.environ.get("PF_ARM", "F1"); SEED = int(os.environ.get("PF_SEED", "0")); STEPS = int(os.environ.get("PF_STEPS", "0"))
assert ARM in ("F1", "PLACEBO", "NOS")
BATCH, LR, EMA_D, CAP_STEPS = 64, 1e-2, 0.999, 20000          # H2: LR 1e-2 (train-only diagnostic)
TMAX, MMAX, PMAX, KMAX = 72, 5, 10, 64
N = TMAX + MMAX + 1 + PMAX; QN = TMAX + MMAX
U_OPEN, M_OPEN, S_OPEN = (0, 1, 5), (1, 2, 3), (3, 4, 5)
WAIST = 2
TAG = os.environ.get("PF_TAG", f"PRISM_F1_{ARM}_s{SEED}")
BAND_BELT = (1, 2, 2, 3, 3, 3)                          # H1 (timing belt): violet opens on the waist / round-2 / Juliet tooth (breath 4)
def n_bands(b): return BAND_BELT[b]

DATA = np.load(".cache/prism_f1_data.npz"); PROJ = np.load(".cache/prism_f1_proj.npy", mmap_mode="r")
C2, C1, VOC = int(DATA["C2"]), int(DATA["C1"]), int(DATA["V"])

# ---- frozen codes ---------------------------------------------------------------------------------------------------------------
_g = np.random.default_rng(20261215)
DIG_A = _g.uniform(-math.pi, math.pi, (10, P)).astype(np.float32)
DEC_A = _g.uniform(-math.pi, math.pi, (12, P)).astype(np.float32)
CODE_A = _g.uniform(-math.pi, math.pi, (C2 + 1, P)).astype(np.float32)
KAP_A = _g.uniform(-math.pi, math.pi, (P,)).astype(np.float32)
STAMP_A = prime_stamp_angles(20, P)
CR, CI = Tensor(np.cos(CODE_A)), Tensor(np.sin(CODE_A))
KPR, KPI = Tensor(np.cos(KAP_A)), Tensor(np.sin(KAP_A))
SR, SI = Tensor(np.cos(STAMP_A)), Tensor(np.sin(STAMP_A))
SUB = Tensor(DATA["SUB"])                                  # (C1, C2+1) round-1 subtree membership


def digit_register(dig):
  """(n, M, 12) digits / -1 -> (n, M, P) complex register: unit(sum_p digit_code[d_p] * decade_code[p]) (D1)."""
  z = np.zeros(dig.shape[:2] + (P,), np.complex64)
  for p in range(12):
    d = dig[..., p]; on = d >= 0
    z[on] += np.exp(1j * (DIG_A[d[on]] + DEC_A[p]))
  m = np.abs(z); z = np.where(m > 0, z / np.maximum(m, 1e-6), 0)
  return z.real.astype(np.float32), z.imag.astype(np.float32)


REG_R, REG_I = digit_register(DATA["dig"])


# ---- parameters -----------------------------------------------------------------------------------------------------------------
UNITS = ("uv", "uw", "up", "uq")


def init_params(seed):
  Tensor.manual_seed(seed); u = lambda *s: Tensor.uniform(*s, low=-math.pi, high=math.pi)
  Pd = {"theta": u(VOC, P), "flag": u(4, P), "cert": u(5, P), "qrole": u(P), "mrole": u(P), "log_tau": Tensor([math.log(10.0)])}
  for n in UNITS:
    Pd[f"{n}_vr"], Pd[f"{n}_vi"], Pd[f"{n}_al"] = Tensor.randn(KREF, P), Tensor.randn(KREF, P), u(P)
  Tensor.realize(*Pd.values())
  for n in UNITS:
    vr, vi = Pd.pop(f"{n}_vr"), Pd.pop(f"{n}_vi")
    for j in range(KREF): Pd[f"{n}_vr{j}"], Pd[f"{n}_vi{j}"] = vr[j].contiguous().realize(), vi[j].contiguous().realize()
  assert not any(k.startswith(("b0", "b1", "breath")) for k in Pd), "C3: no breath-indexed parameter"
  return Pd


def refl_m(Pd, name, zr, zi, adj=False):
  """NOBIAS's refl / refl_adj (same math, same order) with each reflection's inner product MATERIALIZED (.contiguous()):
  the fused form recomputed it per output element (P x P work per element; 0.2-1.5 s kernels in the profile). FW-10 checks
  equality with run_rel_dsl_pure.refl / refl_adj."""
  if adj: ar_, ai_ = phasor(Pd[f"{name}_al"]); zr, zi = cmul(zr, zi, ar_, -ai_)
  for j in (reversed(range(KREF)) if adj else range(KREF)):
    vr, vi = Pd[f"{name}_vr{j}"], Pd[f"{name}_vi{j}"]
    c = 2.0 / ((vr * vr + vi * vi).sum() + 1e-6)
    ar = (zr * vr + zi * vi).sum(-1, keepdim=True).contiguous(); ai = (zi * vr - zr * vi).sum(-1, keepdim=True).contiguous()
    zr, zi = (zr - c * (vr * ar - vi * ai)).contiguous(), (zi - c * (vr * ai + vi * ar)).contiguous()
  return (zr, zi) if adj else cmul(zr, zi, *phasor(Pd[f"{name}_al"]))


def stamp(slot): return SR[slot], SI[slot]


def U_b(Pd, name, b, zr, zi, clock0=False):
  """G1: conj(s_b) * U(s_b * z)."""
  sr, si = stamp(0 if clock0 else b)
  xr, xi = cmul(zr, zi, sr, si); yr, yi = refl_m(Pd, name, xr, xi); return cmul(yr, yi, sr, -si)


def U_b_adj(Pd, name, b, zr, zi, clock0=False):
  """U_b^H = conj(s_b) * U^H(s_b * z)."""
  sr, si = stamp(0 if clock0 else b)
  xr, xi = cmul(zr, zi, sr, si); yr, yi = refl_m(Pd, name, xr, xi, adj=True); return cmul(yr, yi, sr, -si)


def rms(r, i):
  n = ((r * r + i * i).mean(-1, keepdim=True) + 1e-6).sqrt(); return r / n, i / n


# I1: the replaced state keeps RELATIVE MAGNITUDES per plane (RMS per node; radius = confidence), as NOBIAS's bus-honest breath;
# per-plane unit() erased the radius, so a broad (uncertain) posterior over 283 frozen codes was unreachable (train loss 5.31 vs
# the label-prior loss 3.42). PF_SNORM=unit restores the old form (diagnostics only).
SNORM = unit if os.environ.get("PF_SNORM", "rms") == "unit" else rms


def struct_anchors(Pi, b, fr0, fi0, wr, wi, regr, regi):
  """F1: unit(S_b @ kind flags) x local content. Tokens x word phase, mentions x digit register, question = structure only.
  (Pairs: x the certificate packet, applied in forward.) Returns token, mention, question anchors and the full structural field."""
  S = Pi[:, :n_bands(b)].sum(1)                                       # (B, N, N) band-limited projector (structure only)
  ar, ai = unit(S @ fr0, S @ fi0)
  return (cmul(ar[:, :TMAX], ai[:, :TMAX], wr, wi), cmul(ar[:, TMAX:QN], ai[:, TMAX:QN], regr, regi),
          (ar[:, QN:QN + 1], ai[:, QN:QN + 1]), (ar, ai))


# ---- forward --------------------------------------------------------------------------------------------------------------------
def forward(Pd, bt, arm=ARM, clock0=False, perturb=None):
  """bt: dict of batch tensors. Returns dict(r2=[B,M,C2+1] x6, pr=[B,PMAX] x6, aux)."""
  tok, tmask, offo, qmask, mmask, regr, regi = bt["tok"], bt["tmask"], bt["offo"], bt["qmask"], bt["mmask"], bt["regr"], bt["regi"]
  pin, pmask, PB, PBm, jul, Pi = bt["pin"], bt["pmask"], bt["PB"], bt["PBm"], bt["jul"], bt["Pi"]
  B = tok.shape[0]
  kind = Tensor(np.array([0] * TMAX + [1] * MMAX + [2] + [3] * PMAX, np.int32))
  fr0, fi0 = phasor(onehot(kind, 4) @ Pd["flag"])                    # (N, P) structure: node-kind flags
  fr0, fi0 = fr0.reshape(1, N, P).expand(B, N, P), fi0.reshape(1, N, P).expand(B, N, P)
  wr, wi = phasor(onehot(tok, VOC) @ Pd["theta"]); wr, wi = wr * tmask.unsqueeze(-1), wi * tmask.unsqueeze(-1)   # token content
  qrr, qri = phasor(Pd["qrole"]); mrr, mri = phasor(Pd["mrole"]); tau = Pd["log_tau"].exp()
  cert = Tensor.zeros(B, PMAX, dtype=dtypes.int); cst = Tensor.zeros(B, PMAX, dtype=dtypes.int)   # certificate code + its stamp slot
  cm, cv = Tensor.zeros(B, PMAX), Tensor.zeros(B, PMAX)              # E1: commits (mask, value)
  out_r2, out_pr, aux = [], [], {}
  zmr = zmi = zpr = zpi = None; prev_pl = None
  for b in range(NBR):
    (atr, ati), (amr, ami), (aqr, aqi), (ar, ai) = struct_anchors(Pi, b, fr0, fi0, wr, wi, regr, regi)
    # ---- S corner: commit + Juliet (E1), before this breath's messages; discrete, no grad
    if b in S_OPEN and arm != "NOS":
      p = prev_pl.detach().sigmoid(); live = pmask * (1 - cm) * jul.unsqueeze(-1)
      conf = (p - 0.5).abs() * live; pick = onehot(conf.argmax(-1), PMAX) * (conf.max(-1, keepdim=True) > 0).cast(dtypes.float)
      v = (p > 0.5).cast(dtypes.float)
      mis = (cm.unsqueeze(1) * (PB - cv.unsqueeze(1)).abs()).sum(-1)              # (B, K) mismatches with prior commits
      mis_v = mis + (pick.unsqueeze(1) * (PB - v.unsqueeze(1)).abs()).sum(-1)
      any_v = ((PBm * (mis_v < 0.5).cast(dtypes.float)).sum(-1, keepdim=True) > 0).cast(dtypes.float)
      vf = any_v * v + (1 - any_v) * (1 - v)                                    # UNSAT -> flip (a proof)
      cm = (cm + pick).detach(); cv = (cv + pick * vf).detach()
      cons = PBm * ((cm.unsqueeze(1) * (PB - cv.unsqueeze(1)).abs()).sum(-1) < 0.5).cast(dtypes.float)   # (B, K)
      ncons = cons.sum(-1, keepdim=True); wired = (cons.unsqueeze(-1) * PB).sum(1)                       # (B, PMAX)
      has = (ncons > 0.5).cast(dtypes.float)
      known = (wired > ncons - 0.5).cast(dtypes.float) * has; dead = (wired < 0.5).cast(dtypes.float) * has
      proof = pick * (1 - any_v)
      code = (pick * (1 - proof)) * (1 + (1 - vf)) + (1 - pick * (1 - proof)) * (known * 3 + dead * 4)   # 1/2 commit, 3/4 proof
      new = (cert == 0).cast(dtypes.float) * (code > 0.5).cast(dtypes.float) * pmask
      cert = (new > 0.5).where(code.cast(dtypes.int), cert).detach(); cst = (new > 0.5).where(b, cst).detach()
    ccr, cci = phasor(onehot(cert, 5) @ Pd["cert"]); csr, csi = onehot(cst, 20) @ SR, onehot(cst, 20) @ SI
    pcr, pci = cmul(ccr, cci, csr, csi)                                # certificate packet = code x its breath stamp (local)
    apr, api = cmul(ar[:, QN + 1:], ai[:, QN + 1:], pcr, pci)          # pair anchors = structure x certificate packet
    if b == 0: zmr, zmi, zpr, zpi = amr, ami, apr, api
    # ---- messages (synchronous: from the previous states)
    mmr, mmi = Tensor.zeros(B, MMAX, P), Tensor.zeros(B, MMAX, P); m_open = 0.0
    if b in U_OPEN:
      for o in range(13):
        A = offo[:, o]                                                 # (B, M, T)
        xr, xi = cmul(A @ atr, A @ ati, *stamp(7 + o)); mmr, mmi = mmr + xr, mmi + xi
      qr_, qi_ = unit((qmask.unsqueeze(-1) * atr).sum(1, keepdim=True), (qmask.unsqueeze(-1) * ati).sum(1, keepdim=True))
      qr_, qi_ = cmul(*cmul(qr_, qi_, aqr, aqi), qrr, qri)
      mmr, mmi = mmr + qr_ * mmask.unsqueeze(-1), mmi + qi_ * mmask.unsqueeze(-1); m_open = 1.0
    if b in S_OPEN:
      xr, xi = cmul(zpr, zpi, mrr, -mri); Ct = pin.transpose(1, 2)    # (B, M, PMAX)
      mmr, mmi = mmr + Ct @ xr, mmi + Ct @ xi; m_open = 1.0
    if b in M_OPEN:
      xr, xi = cmul(zmr, zmi, mrr, mri); pmr, pmi = pin @ xr, pin @ xi
      zpr, zpi = SNORM(*cmul(apr, api, *U_b(Pd, "uw", b, *rms(pmr, pmi), clock0)))
    if m_open: zmr, zmi = SNORM(*cmul(amr, ami, *U_b(Pd, "uv", b, *rms(mmr, mmi), clock0)))
    if perturb is not None and b == WAIST: zmr, zmi, zpr, zpi = perturb(zmr, zmi, zpr, zpi)
    # ---- readouts vs frozen codes
    cpr, cpi = U_b_adj(Pd, "up", b, CR, CI, clock0)                     # codes pulled back once: Re<U_b z, c> = Re<z, U_b^H c>
    r2 = (zmr @ cpr.T + zmi @ cpi.T) * (tau / P)                       # (B, M, C2+1)
    kpr, kpi = U_b_adj(Pd, "uq", b, KPR.reshape(1, P), KPI.reshape(1, P), clock0)
    pl = (zpr * kpr + zpi * kpi).sum(-1) * (tau / P)                   # (B, PMAX)
    out_r2.append(r2); out_pr.append(pl); prev_pl = pl
    # ---- the waist (A2): snap mentions + pairs, straight-through
    if b == WAIST:
      aux["pre_waist"] = (zmr, zmi, zpr, zpi)
      c = onehot(r2.detach().argmax(-1), C2 + 1)                       # (B, M, C2+1)
      hr, hi = c @ cpr, c @ cpi                                        # = U_b^H code_argmax (linear in the code)
      zmr, zmi = hr + (zmr - zmr.detach()), hi + (zmi - zmi.detach())
      sg = (pl.detach() > 0).cast(dtypes.float).unsqueeze(-1) * 2 - 1
      kr, ki = sg * kpr, sg * kpi                                      # = U_b^H (+-kappa)
      zpr, zpi = kr + (zpr - zpr.detach()), ki + (zpi - zpi.detach())
  aux.update(cert=cert, cst=cst, cm=cm, cv=cv)
  return out_r2, out_pr, aux


def loss_fn(out_r2, out_pr, bt):
  r2t, r1t, mm, pl, pm = bt["r2"], bt["r1"], bt["mmask"], bt["plab"], bt["pmask"]
  r2ok = mm * (r2t >= 0).cast(dtypes.float); r1ok = mm * (r1t >= 0).cast(dtypes.float)
  oh2 = onehot(r2t.maximum(0), C2 + 1); sub = onehot(r1t.maximum(0), C1) @ SUB   # (B, M, C2+1) target subtree mask
  tot = 0.0
  for b in range(NBR):
    lg = out_r2[b]; m = lg.max(-1, keepdim=True).detach(); lse = (lg - m).exp().sum(-1).log() + m.squeeze(-1)
    if b <= WAIST:
      num = ((lg - m).exp() * sub).sum(-1).maximum(1e-30).log() + m.squeeze(-1); lm = ((lse - num) * r1ok).sum() / r1ok.sum().maximum(1)
    else:
      num = (lg * oh2).sum(-1); lm = ((lse - num) * r2ok).sum() / r2ok.sum().maximum(1)
    x = out_pr[b]; bce = (x.maximum(0) - x * pl + (1 + (-x.abs()).exp()).log()) * pm
    tot = tot + lm + bce.sum() / pm.sum().maximum(1)
  return tot / NBR


# ---- batches --------------------------------------------------------------------------------------------------------------------
def batch(idx, arm=ARM, rng=None):
  D = DATA; off = D["off"][idx]; B = len(idx)
  if arm == "PLACEBO":                                               # token -> mention edges routed to a deranged mention (fixed per problem)
    off = off.copy()
    for k, i in enumerate(idx):
      M = int(D["mmask"][i].sum())
      if M > 1:
        perm = np.random.default_rng(777 + int(i)).permutation(M)
        while (perm == np.arange(M)).any(): perm = np.roll(perm, 1) if M == 2 else np.random.default_rng(int(perm.sum()) + int(i)).permutation(M)
        off[k, :M] = off[k, perm]
  offo = np.stack([(off == o).astype(np.float32) for o in range(13)], 1)          # (B, 13, M, T)
  pin = np.zeros((B, PMAX, MMAX), np.float32)
  for k, i in enumerate(idx):
    for p in range(PMAX):
      if D["pmask"][i, p]: pin[k, p, D["pmem"][i, p, 0]] = pin[k, p, D["pmem"][i, p, 1]] = 1
  T = lambda a, dt=np.float32: Tensor(np.ascontiguousarray(a).astype(dt))
  return dict(tok=T(D["tok"][idx], np.int32), tmask=T(D["tmask"][idx]), offo=T(offo), qmask=T(D["qmask"][idx]), mmask=T(D["mmask"][idx]),
              regr=T(REG_R[idx]), regi=T(REG_I[idx]), pin=T(pin), pmask=T(D["pmask"][idx]), PB=T(D["PB"][idx]), PBm=T(D["PBm"][idx]),
              jul=T(D["jul"][idx]), Pi=T(PROJ[idx]), r2=T(D["r2"][idx], np.int32), r1=T(D["r1"][idx], np.int32), plab=T(D["plab"][idx]))


KEYS = ("tok", "tmask", "offo", "qmask", "mmask", "regr", "regi", "pin", "pmask", "PB", "PBm", "jul", "Pi", "r2", "r1", "plab")


def pack(bt): return [bt[k] for k in KEYS]
def unpack(a): return dict(zip(KEYS, a))


def splits():
  test = DATA["test"].astype(bool); return np.nonzero(~test)[0], np.nonzero(test)[0]


EVAL_B = 64


def run_eval(Pd, idx, arm=ARM, clock0=False):
  """-> per problem: r2 logits (6, M, C2+1), pair logits (6, PMAX). Fixed shapes (EVAL_B), last chunk padded by repetition."""
  @TinyJit
  def f(*a):
    o2, op, _ = forward(Pd, unpack(a), arm, clock0)
    return Tensor.stack(*o2, dim=1).realize(), Tensor.stack(*op, dim=1).realize()
  R2, PR = [], []
  for s in range(0, len(idx), EVAL_B):
    ch = list(idx[s:s + EVAL_B]); full = ch + [ch[k % len(ch)] for k in range(EVAL_B - len(ch))]
    a, b = f(*pack(batch(np.array(full), arm))); R2.append(a.numpy()[:len(ch)]); PR.append(b.numpy()[:len(ch)])
  return np.concatenate(R2), np.concatenate(PR)


def metrics(idx, R2, PR):
  D = DATA; out = {}
  for b in range(NBR):
    p2 = R2[:, b].argmax(-1); mm = D["mmask"][idx] > 0
    sub = DATA["SUB"]; r1p = (np.exp(R2[:, b] - R2[:, b].max(-1, keepdims=True)) @ sub.T).argmax(-1)
    out[f"r2_b{b + 1}"] = float((p2 == D["r2"][idx])[mm].mean()); out[f"r1_b{b + 1}"] = float((r1p == D["r1"][idx])[mm].mean())
    pm = D["pmask"][idx] > 0; y = D["plab"][idx][pm]; s = PR[:, b][pm]
    o = np.argsort(s); rk = np.empty(len(s)); rk[o] = np.arange(len(s)); npos = y.sum()
    out[f"pair_auc_b{b + 1}"] = float((rk[y > 0].sum() - npos * (npos - 1) / 2) / max(1, npos * (len(y) - npos)))
  return out


def answers(idx, R2, PR):
  """F1-ANS: argmax over ALL label states of sum_i log p_i(r2 color) + sum_pairs log p(pair label), breath-6 readout."""
  per = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
  rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]
  cmap = {int(c, 16): k for k, c in enumerate(DATA["r2_colors"])}; ok = {}
  for j, i in enumerate(idx):
    if not per[int(i)]["juliet"]: continue
    z = np.load(f".cache/prism_f1_juliet/{int(i)}.npz"); n = z["sig_r2"].shape[1]
    lg = R2[j, -1, :n]; lp = lg - lg.max(-1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    cls = np.vectorize(lambda c: cmap.get(int(c), C2))(z["sig_r2"]) if len(z["sig_r2"]) else np.zeros((0, n), int)
    s = lp[np.arange(n)[None, :], cls].sum(-1)
    x = PR[j, -1]; lw, lu = -np.logaddexp(0, -x), -np.logaddexp(0, x)
    bits = (z["sig_pairs"][:, None] >> np.arange(PMAX)[None, :]) & 1; pm = DATA["pmask"][i] > 0
    s = s + ((bits * lw + (1 - bits) * lu) * pm).sum(-1)
    ok[int(i)] = str(z["values"][z["sig_value"][s.argmax()]]) == rows[int(i)]["gold"]
  return ok


def ema_swap(Pd, E):
  for k in Pd: Pd[k], E[k] = E[k], Pd[k]


if __name__ == "__main__":
  tr, te = splits(); Pd = init_params(SEED); params = list(Pd.values())
  for t in params: t.requires_grad = True
  opt = AdamW(params, lr=LR, weight_decay=0.01); npar = sum(int(np.prod(t.shape)) for t in params)
  E = {k: v.detach().contiguous().realize() for k, v in Pd.items()}

  @TinyJit
  def step_fn(*a):
    bt = unpack(a)
    with Tensor.train():
      opt.zero_grad(); o2, op, _ = forward(Pd, bt); lo = loss_fn(o2, op, bt); lo.backward()
      gn = Tensor.stack(*[(t.grad ** 2).sum() for t in params]).sum().sqrt(); coef = (1.0 / (gn + 1e-6)).minimum(1.0)
      ok = lo.isfinite()
      for t in params: t.grad = ok.where(t.grad * coef, 0.0)
      opt.step()
      for k in Pd: E[k].assign(E[k] * EMA_D + Pd[k].detach() * (1 - EMA_D))
      Tensor.realize(lo, *E.values())
      return lo

  rng = np.random.default_rng(SEED); print(f"[prism] {TAG} arm {ARM} | train {len(tr)} test {len(te)} | params {npar} | P {P} | {Tensor.zeros(1).device}", flush=True)
  t0 = time.time(); curve = []; ema_l = None; hist = {}; stop = STEPS or CAP_STEPS
  for step in range(1, CAP_STEPS + 1):
    lo = float(step_fn(*pack(batch(rng.choice(tr, BATCH)))).numpy())
    ema_l = lo if ema_l is None else ema_l + (lo - ema_l) * (1 - 0.5 ** (1 / 200))   # B2: half-life 200 steps
    hist[step] = ema_l
    if step % 500 == 0:
      print(f"[prism] {TAG} step {step} loss {lo:.4f} ema {ema_l:.4f} ({(time.time() - t0) / step:.3f} s/step)", flush=True)
      armed = ema_l <= 0.95 * hist[500]                              # H3: the plateau rule arms only after the loss has fallen 5%
      if not STEPS and armed and step >= 1500 and (hist[step - 1000] - ema_l) / hist[step - 1000] < 0.01: stop = step   # B2
    if step >= stop: break
  if os.environ.get("PF_NOEVAL") == "1": print(f"[prism] {TAG} NOEVAL stop at {step} ema {ema_l:.4f}", flush=True); sys.exit(0)
  ema_swap(Pd, E)                                                    # B1: the bars read the EMA weights
  R2, PR = run_eval(Pd, te); M = metrics(te, R2, PR); A = answers(te, R2, PR)
  R2n, PRn = run_eval(Pd, te, ARM, clock0=True); M0 = metrics(te, R2n, PRn); A0 = answers(te, R2n, PRn)
  out = dict(tag=TAG, arm=ARM, seed=SEED, steps=step, params=npar, ema=True, **M, ans=float(np.mean(list(A.values()))), ans_n=len(A),
             clock0={**M0, "ans": float(np.mean(list(A0.values())))}, ans_per={str(k): bool(v) for k, v in A.items()})
  ema_swap(Pd, E); R2r, PRr = run_eval(Pd, te); out["raw"] = {**metrics(te, R2r, PRr), "ans": float(np.mean(list(answers(te, R2r, PRr).values())))}
  np.savez(f".cache/{TAG}_P.npz", **{k: E[k].numpy() for k in E})
  json.dump(out, open(f".cache/{TAG}.json", "w"))
  print(f"[prism] {TAG} FINAL steps {step} ANS {out['ans']:.4f} (n {len(A)}) | r1_b6 {M['r1_b6']:.4f} r2_b6 {M['r2_b6']:.4f} "
        f"pair_auc_b6 {M['pair_auc_b6']:.4f} | clock0 ANS {out['clock0']['ans']:.4f}", flush=True)

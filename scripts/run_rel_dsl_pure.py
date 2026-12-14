"""THE CANONICAL WAVE ENGINE on the rel-DSL depth split (docs/V3_REL_DSL_PURE_PREREG.md; Bryce 12-12, word given for the queue).

Structure-native: the engine reads the typed factor graph, never raw tokens. Canonical (docs/BREATHING_TRANSFORMER_CANONICAL.md):
NO dot-product attention, NO RoPE, NO residual stream, NO MLP, NO dense weight matrix. What it has:
  * CODEBOOKS (lookup phases): anonymous symbol phases theta, role phases rho (arg / result / minuend), op and flag phases.
  * THE RAINBOW PRISM (front bookend, over STRUCTURE): the graph Fourier transform of each problem's factor graph (normalized
    Laplacian eigenbasis, computed per item; no learned weights; exactly invertible). Eigenvalues split by DECADE (log-10 gears):
    red [0, 0.1) = global structure, green [0.1, 1) = mid, violet [1, 2] = local identities. The breaths walk the spectrum coarse ->
    fine: breaths 0-3 see red, 4-6 red+green, 7-9 everything (the anchors are band-limited, then re-normalized to the unit circle).
  * MESSAGE PASSING ALONG THE FACTOR GRAPH by phase binding: var -> factor = bind each var with its role phase, bundle at the factor,
    bind with the factor's anchor; factor -> var = unbind the role (conjugate) and bundle at the var. Every map between is a UNITARY
    of complex Householder reflections + a diagonal phase (no dense matrix).
  * REPLACED STATE: z_v <- unit(anchor_v * known_v * U_v(messages)); nothing accumulates.
  * THE NOTEBOOK (alternation; the executor in the loop): each breath a var's chosen factor FIRES iff its other vars are known;
    a fired var is bound with the known code * the PRIME-CLOCK stamp of the breath it became known (wave packet = clock x state).
  * SCORES ONLY AGAINST A FROZEN CODE: s(v, f) = tau * Re< U_p(y_f * conj(rho_role) * conj(z_v)), kappa > / P (learned content meets
    learned content only by binding).
Arms (RD_FORM): PURE (all of the above) | NOPRISM (anchors full-band every breath) | PLACEBO (messages along a RELABELLED graph:
each item's factors permuted for message passing; anchors, pointer mask and targets true).
Same data / loss / batch / steps / lr / breaths as the banked TGNOTEBOOK comparator (cov 0.03125, 8000 steps, bs 64, lr 3e-4, NB 10).
"""
import json, math, os, sys, time
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_state_dict
from mycelium import rel_dsl as RD
from mycelium.wave_v3.pure_bt import prime_stamp_angles

FORM = os.environ.get("RD_FORM", "PURE"); SEED = int(os.environ.get("RD_SEED", "0")); COV = float(os.environ.get("RD_COV", "0.03125"))
STEPS = int(os.environ.get("RD_STEPS", "8000")); NB = int(os.environ.get("RD_NB", "10")); P = int(os.environ.get("RD_P", "256"))
BATCH, LR, KREF = 64, 3e-4, 4
assert FORM in ("PURE", "NOPRISM", "PLACEBO", "ROLE", "READY", "READYNW", "BUS", "WAVE", "WAVENW", "WB", "CONJ", "EDGE", "NOBIAS")
# ROLE = PURE + per-role score term vs the frozen code (form 2); READY = ROLE + the readiness route (form 3: the notebook's certified
# "k of this factor's other vars are known" scored vs the frozen code); READYNW = READY with the wave content score off (control)
# BUS = READY with a bus-honest breath (form 4, docs/V3_REL_DSL_BUS_PREREG.md): bind role -> bundle (magnitude kept) -> exclude self ->
# conjugate unbind BEFORE any unitary -> bind the factor anchor -> RMS-normalize -> U_v. The 12-13 autopsy: as built, U_f sat between
# the role bind and its conjugate unbind, so the unbind recovered nothing (0.055 = the random floor vs 1.00 for the honest bundle).
ROLES, READY, BUS = FORM in ("ROLE", "READY", "READYNW", "BUS", "WAVE", "WAVENW", "WB", "CONJ", "EDGE"), FORM in ("READY", "READYNW", "BUS"), FORM in ("BUS", "WAVE", "WAVENW", "WB", "CONJ", "EDGE", "NOBIAS")
# WAVE = form 5 (docs/V3_REL_DSL_WAVE_PREREG.md): the bus-honest breath + COMMIT-AT-FIRE (a var's pick freezes at the breath the notebook
# fires it), NO readiness term: which factor is ready must travel as waves. WAVENW = WAVE with the wave content score off (control).
# WB = form 6 (docs/V3_REL_DSL_WB_PREREG.md): WAVE + WRITE-BACK trained (a fired var's flag is rewritten as KNOWN in the anchors each
# breath: the executor writes a derived fact in the givens' format). RD_WRITEBACK=1 = the same switch for inference diagnostics.
# CONJ = form 7 (docs/V3_REL_DSL_CONJ_PREREG.md): WB with the factor anchor CONJUGATE-unbound (m_f * conj(a_f)): the anchor's per-item
# random symbols cancel each member's own (the conjugate-mirror rule; forms 4-6 bound WITH a_f: given-count R^2 0.36 vs 0.80).
CONJ = FORM in ("CONJ", "EDGE", "NOBIAS")
# EDGE = form 8 (docs/V3_REL_DSL_EDGE_PREREG.md): CONJ with NO per-item symbol phase (Bryce 12-13, "one step, not two"): identity is carried
# by the edges (incidence) and the prism's graph-spectral position; var anchors = flag only, factor anchors = roles x op. theta removed.
SYMFREE = FORM in ("EDGE", "NOBIAS")
# NOBIAS = form 9 (docs/V3_REL_DSL_NOBIAS_PREREG.md): EDGE with ONE change, NO per-role code score (rb_r): ROLES off. The form-8 autopsy:
# the learned role constant (result vs arg, x tau ~21) is a shortcut ("pick the factor you are the RESULT of") that the waves cannot
# overrule at depth: inverse-solve vars that are also some factor's result are stuck 55-66%; equalizing rb at inference: DEEP 0.933 x2.
WRITEBACK = FORM in ("WB", "CONJ", "EDGE", "NOBIAS") or os.environ.get("RD_WRITEBACK", "0") == "1"
COMMIT, NOWAVES = FORM in ("WAVE", "WAVENW", "WB", "CONJ", "EDGE", "NOBIAS"), FORM in ("READYNW", "WAVENW")
def code_score(Pd, name): return (Pd[name].cos() * KR + Pd[name].sin() * KI).sum() * (1.0 / P)   # learned phase vs frozen kappa
TAG = f"PURE{'' if FORM == 'PURE' else '_' + FORM}_depth2c{COV:g}_s{SEED}"
TAG = os.environ.get("RD_TAG", TAG)                 # smoke runs override (never clobber a run output)
BANDS = (0.1, 1.0)                                   # decade edges on the normalized-Laplacian spectrum [0, 2]
def n_bands_seen(b): return 1 + (3 * b) // NB        # NB=10: breaths 0-3 -> 1 band, 4-6 -> 2, 7-9 -> 3


# ---- the prism (host side, per item) -------------------------------------------------------------------------------------------
def prism(arrs):
  """-> (B, 3, N, N) band projectors over the joint node set [vars; factors] (pads isolated: projected to 0)."""
  vm, fm, A, Rz, Mz = arrs[1], arrs[3], arrs[4], arrs[5], arrs[6]
  B, F, V = A.shape; N = V + F; out = np.zeros((B, 3, N, N), np.float32)
  for k in range(B):
    inc = ((A[k] + Rz[k] + Mz[k]) > 0).astype(np.float64)                     # F x V
    W = np.zeros((N, N)); W[:V, V:] = inc.T; W[V:, :V] = inc
    real = np.concatenate([vm[k], fm[k]]).astype(bool); idx = np.nonzero(real)[0]
    Wr = W[np.ix_(idx, idx)]; d = Wr.sum(1); di = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    L = np.eye(len(idx)) - di[:, None] * Wr * di[None, :]
    lam, U = np.linalg.eigh(L)
    band = np.digitize(lam, BANDS)                                              # 0 red, 1 green, 2 violet
    for c in range(3):
      Uc = U[:, band == c]; out[k, c][np.ix_(idx, idx)] = Uc @ Uc.T
  return out


def placebo_perm(arrs, rng):
  """(B, F, F) per-item random permutation of the real factors (for message passing only)."""
  fm = arrs[3]; B, F = fm.shape; Pm = np.zeros((B, F, F), np.float32)
  for k in range(B):
    r = np.nonzero(fm[k])[0]; q = np.arange(F); q[r] = rng.permutation(r); Pm[k, np.arange(F), q] = 1.0
  return Pm


# ---- complex helpers -------------------------------------------------------------------------------------------------------
def cmul(ar, ai, br, bi): return ar * br - ai * bi, ar * bi + ai * br
def unit(r, i, eps=1e-6):
  m = (r * r + i * i + eps).sqrt(); return r / m, i / m
def phasor(a): return a.cos(), a.sin()


def refl(Pd, name, zr, zi):
  """unitary U = diag(e^{i alpha}) H_k ... H_1, H = I - 2 v v^H / |v|^2 (no dense matrix)."""
  for j in range(KREF):
    vr, vi = Pd[f"{name}_vr{j}"], Pd[f"{name}_vi{j}"]
    c = 2.0 / ((vr * vr + vi * vi).sum() + 1e-6)
    ar = (zr * vr + zi * vi).sum(-1, keepdim=True); ai = (zi * vr - zr * vi).sum(-1, keepdim=True)
    zr, zi = (zr - c * (vr * ar - vi * ai)).contiguous(), (zi - c * (vr * ai + vi * ar)).contiguous()   # materialize: no fused recompute
  return cmul(zr, zi, *phasor(Pd[f"{name}_al"]))


def refl_adj(Pd, name, zr, zi):
  """U^H z = H_1 ... H_k diag(e^{-i alpha}) z (each H is Hermitian)."""
  ar_, ai_ = phasor(Pd[f"{name}_al"]); zr, zi = cmul(zr, zi, ar_, -ai_)
  for j in reversed(range(KREF)):
    vr, vi = Pd[f"{name}_vr{j}"], Pd[f"{name}_vi{j}"]
    c = 2.0 / ((vr * vr + vi * vi).sum() + 1e-6)
    ar = (zr * vr + zi * vi).sum(-1, keepdim=True); ai = (zi * vr - zr * vi).sum(-1, keepdim=True)
    zr, zi = zr - c * (vr * ar - vi * ai), zi - c * (vr * ai + vi * ar)
  return zr, zi


def init_params(seed):
  Tensor.manual_seed(seed); u = lambda *s: Tensor.uniform(*s, low=-math.pi, high=math.pi)
  Pd = {"theta": u(RD.NID, P), "rho": u(3, P), "op": u(4, P), "flag": u(4, P), "known": u(P), "log_tau": Tensor([math.log(10.0)])}
  for n in ("uf", "uv", "up"):
    Pd[f"{n}_vr"], Pd[f"{n}_vi"], Pd[f"{n}_al"] = Tensor.randn(KREF, P), Tensor.randn(KREF, P), u(P)
  Tensor.realize(*Pd.values())          # tinygrad: draws depend on REALIZE order -> pin them all here, in one call
  # tinygrad: never slice rows of a parameter inside the step (each slice's grad is padded back to full shape and the pads fuse
  # into one serial kernel: 300 of 343 ms per step). Same draws, stored one row per parameter.
  rho = Pd.pop("rho")
  for r in range(3): Pd[f"rho{r}"] = rho[r].contiguous().realize()
  for n in ("uf", "uv", "up"):
    vr, vi = Pd.pop(f"{n}_vr"), Pd.pop(f"{n}_vi")
    for j in range(KREF): Pd[f"{n}_vr{j}"], Pd[f"{n}_vi{j}"] = vr[j].contiguous().realize(), vi[j].contiguous().realize()
  if ROLES:
    for r in range(3): Pd[f"rb{r}"] = u(P).realize()   # drawn after the PURE draws: PURE's init is unchanged
  if READY:
    for n in ("rd_all", "rd_frac"): Pd[n] = u(P).realize()   # drawn after the ROLE draws: ROLE's init is unchanged
  if BUS:                                                    # no factor-side unitary in the bus-honest breath (draws above unchanged)
    for k in [k for k in Pd if k.startswith("uf_")]: del Pd[k]
  if SYMFREE: del Pd["theta"]                                # symbol-free: no per-item symbol phase (draws above unchanged)
  return Pd


def consts():
  a = prime_stamp_angles(NB + 1, P); k = np.random.default_rng(20261212).uniform(-math.pi, math.pi, size=P).astype(np.float32)
  return Tensor(np.cos(a).astype(np.float32)), Tensor(np.sin(a).astype(np.float32)), Tensor(np.cos(k)), Tensor(np.sin(k))


SR, SI, KR, KI = consts()


def onehot(idx, n): return (idx.unsqueeze(-1) == Tensor.arange(n)).cast(dtypes.float)


def bus_breath(Pd, tr_, ti_, kr, ki, avr, avi, afr, afi, C, Cm, rr, ri, B, V, F):
  """Form 4: one bus-honest breath. msg(f->v) = conj(rho_rv) * (m_f - rho_rv * t_v) * a_f  (the OTHER members, relative-role bound,
  in the factor's frame). Var update: z_v = anchor_v * notebook_v * U_v(rms(sum_f msg)). Score: Re< U_p(msg(f->v)), kappa >/P, pulled
  back once: kappa' = U_p^H kappa, so s = Re<conj(rho_r) m_f a_f, kappa'>/P - Re<t_v a_f, kappa'>/P (exact)."""
  if CONJ: afi = -afi                                                 # form 7: unbind the factor anchor with its conjugate
  mr, mi = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
  for r in range(3):                                                  # bundle, magnitude kept (no per-plane unit)
    br_, bi_ = cmul(tr_, ti_, rr[r], ri[r]); mr = mr + Cm[r] @ br_; mi = mi + Cm[r] @ bi_
  wr, wi = cmul(mr, mi, afr, afi)                                     # m_f * a_f
  kr_, ki_ = refl_adj(Pd, "up", KR.reshape(1, P), KI.reshape(1, P))   # kappa'
  cr, ci = cmul(afr, afi, kr_, -ki_)                                  # a_f * conj(kappa')   (B, F, P)
  t2 = (tr_ @ cr.transpose(1, 2) - ti_ @ ci.transpose(1, 2)) * (1.0 / P)   # Re<t_v a_f, kappa'>/P   (B, V, F)
  gr, gi = Tensor.zeros(B, V, P), Tensor.zeros(B, V, P); sar, sai = Tensor.zeros(B, V, P), Tensor.zeros(B, V, P)
  lg = Tensor.zeros(B, V, F)
  for r in range(3):
    ur_, ui_ = cmul(wr, wi, rr[r], -ri[r])                            # conj(rho_r) m_f a_f   (B, F, P)
    Ct = Cm[r].transpose(1, 2); gr = gr + Ct @ ur_; gi = gi + Ct @ ui_
    sar = sar + Ct @ afr; sai = sai + Ct @ afi                        # sum of a_f over v's role-r factors (for exclude-self)
    qr, qi = cmul(ur_, ui_, kr_, -ki_); t1 = (qr.sum(-1) * (1.0 / P)).unsqueeze(1)   # Re<conj(rho_r) m_f a_f, kappa'>/P  (B, 1, F)
    s = t1 - t2
    if NOWAVES: s = s * 0.0                                            # control: the wave content score off
    if ROLES: s = s + code_score(Pd, f"rb{r}")
    lg = lg + s * (C[r].transpose(1, 2) > 0).cast(dtypes.float)
  er_, ei_ = cmul(tr_, ti_, sar, sai); gr, gi = gr - er_, gi - ei_      # exclude self: the var's own packet never returns to it
  n = ((gr * gr + gi * gi).mean(-1, keepdim=True) + 1e-6).sqrt(); gr, gi = gr / n, gi / n   # RMS per var: relative magnitudes kept
  zr, zi = cmul(*cmul(avr, avi, kr, ki), *refl(Pd, "uv", gr, gi))
  return lg, (zr, zi)


def forward(Pd, bt, ids, Pi, Pm):
  vf, vm, fo, fm, A, Rz, Mz, pm, tg, dv = bt
  B, V = vf.shape; F = fo.shape[1]
  C = [A, Rz, Mz]                                                     # (B, F, V) role incidence
  Cm = C if Pm is None else [Pm @ c for c in C]                       # message incidence (PLACEBO: relabelled factors)
  rph = [phasor(Pd[f"rho{r}"]) for r in range(3)]; rr, ri = [a for a, _ in rph], [b for _, b in rph]   # 3 x (P,)
  # anchors (front bookend: structure -> phases)
  if SYMFREE: er, ei = Tensor.ones(B, V, P), Tensor.zeros(B, V, P)   # form 8: no symbol; identity = edges + prism position
  else: er, ei = phasor(onehot(ids, RD.NID) @ Pd["theta"])            # (B, V, P) anonymous symbols
  vr0, vi0 = cmul(er, ei, *phasor(onehot(vf, 4) @ Pd["flag"]))
  zr_, zi_ = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
  for r in range(3):                                                  # factor = bundle of its role-bound symbols * its op
    br_, bi_ = cmul(er, ei, rr[r], ri[r]); zr_ = zr_ + C[r] @ br_; zi_ = zi_ + C[r] @ bi_
  fr0, fi0 = cmul(*unit(zr_, zi_), *phasor(onehot(fo, 4) @ Pd["op"]))
  x0r, x0i = vr0.cat(fr0, dim=1), vi0.cat(fi0, dim=1)                 # (B, V+F, P)

  def anchors(b, xr=None, xi=None):
    xr, xi = (x0r, x0i) if xr is None else (xr, xi)
    if Pi is None: return xr, xi
    S = Pi[:, :n_bands_seen(b)].sum(1)                                # (B, N, N) band-limited projector
    return unit(S @ xr, S @ xi)

  known = (vf.cast(dtypes.int) % 2 == 1).cast(dtypes.float); kt = Tensor.zeros(B, V, dtype=dtypes.int)
  inc = ((A + Rz + Mz) > 0).cast(dtypes.float)                        # (B, F, V)
  pmf, dvf = pm.cast(dtypes.float), dv.cast(dtypes.float)
  zr, zi = vr0, vi0; tau = Pd["log_tau"].exp(); out = []
  knr, kni = phasor(Pd["known"])
  fz, cm = Tensor.zeros(B, V, 1), Tensor.zeros(B, V, F)                 # COMMIT: fired mask + the fired pick (one-hot)
  for b in range(NB):
    if WRITEBACK:   # diagnostic (default off): a fired var's flag is rewritten as KNOWN in the anchors (derived = given, to the optics)
      vfe = (vf.cast(dtypes.float) - (vf.cast(dtypes.int) % 2).cast(dtypes.float) + known).cast(dtypes.int)
      wr_, wi_ = cmul(er, ei, *phasor(onehot(vfe, 4) @ Pd["flag"])); ar_, ai_ = anchors(b, wr_.cat(fr0, dim=1), wi_.cat(fi0, dim=1))
    else: ar_, ai_ = anchors(b)
    avr, avi, afr, afi = ar_[:, :V], ai_[:, :V], ar_[:, V:], ai_[:, V:]
    if READY:   # the notebook's certificate per (v, f): other vars of f known (k of n); discrete, no grad, read every breath
      kf = (inc * known.unsqueeze(1)).sum(-1, keepdim=True)            # (B, F, 1) known vars of f
      nf = inc.sum(-1, keepdim=True)
      k_o = (kf - inc * known.unsqueeze(1)).transpose(1, 2); n_o = (nf - inc).transpose(1, 2)   # (B, V, F) excluding v
      rdy = ((k_o >= n_o - 0.5).cast(dtypes.float) * (n_o > 0.5).cast(dtypes.float)).detach(); frac = (k_o / n_o.maximum(1.0)).detach()   # tinygrad: no bool & in a grad graph
      ready_term = rdy * code_score(Pd, "rd_all") + frac * code_score(Pd, "rd_frac")
    # the notebook: a known var carries the known code * the prime stamp of the breath it became known
    oh = onehot(kt, NB + 1); sr, si = oh @ SR, oh @ SI
    kr, ki = cmul(knr, kni, sr, si); kn = known.unsqueeze(-1)
    kr, ki = kn * kr + (1 - kn), kn * ki
    tr_, ti_ = cmul(zr, zi, kr, ki)                                    # var state as the factors see it
    if BUS:
      lg, (zr, zi) = bus_breath(Pd, tr_, ti_, kr, ki, avr, avi, afr, afi, C, Cm, rr, ri, B, V, F)
      if READY: lg = lg + ready_term
      lg = lg * tau * pmf + (pmf - 1) * 1e4
      if COMMIT: lg = lg * (1 - fz) + fz * ((cm - 1) * 1e4)             # committed vars: the fired pick, frozen (no grad)
      out.append(lg)
      ch = lg.detach().argmax(-1); ohc = onehot(ch, F)
      miss = (inc * (1 - known).unsqueeze(1)).sum(-1)
      missc = (ohc * miss.unsqueeze(1)).sum(-1) - (1 - known)
      fire = (dvf > 0) & (known == 0) & (missc <= 0.5)
      if COMMIT:                                                        # tinygrad: no bool & in a grad graph -> float product, detached
        fzn = ((dvf > 0).cast(dtypes.float) * (known == 0).cast(dtypes.float) * (missc <= 0.5).cast(dtypes.float)).detach().unsqueeze(-1)
        cm = (cm + fzn * ohc).detach(); fz = (fz + fzn).detach()
      kt = fire.where(b + 1, kt); known = fire.where(1.0, known)
      continue
    # var -> factor (bind with role, bundle at the factor), bind with the factor anchor through a unitary
    mr, mi = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
    for r in range(3):
      br_, bi_ = cmul(tr_, ti_, rr[r], ri[r]); mr = mr + Cm[r] @ br_; mi = mi + Cm[r] @ bi_
    yr, yi = unit(*cmul(*refl(Pd, "uf", *unit(mr, mi)), afr, afi))   # (B, F, P)
    # factor -> var (unbind the role with its conjugate, bundle at the var)
    gr, gi = Tensor.zeros(B, V, P), Tensor.zeros(B, V, P)
    for r in range(3):
      ur_, ui_ = cmul(yr, yi, rr[r], -ri[r]); Ct = Cm[r].transpose(1, 2); gr = gr + Ct @ ur_; gi = gi + Ct @ ui_
    # pointer scores: (v, f) = Re< U_p(y_f * conj(rho_role) * conj(z~_v)), kappa > / P, summed over the roles v holds in f
    # (exact identity: U_p is unitary, so the frozen code is pulled back once instead of pushing the (B,V,F,P) product forward)
    kr_, ki_ = refl_adj(Pd, "up", KR.reshape(1, P), KI.reshape(1, P))
    lg = Tensor.zeros(B, V, F)
    for r in range(3):
      ur_, ui_ = cmul(yr, yi, rr[r], -ri[r])                          # (B, F, P)
      ar_, ai_ = cmul(ur_, ui_, kr_, -ki_)                            # u_f * conj(k')
      s = (tr_ @ ar_.transpose(1, 2) + ti_ @ ai_.transpose(1, 2)) * (1.0 / P)   # (B, V, F)
      if FORM == "READYNW": s = s * 0.0                                # control: the wave content score off
      if ROLES: s = s + code_score(Pd, f"rb{r}")                      # b_r vs frozen kappa
      lg = lg + s * (C[r].transpose(1, 2) > 0).cast(dtypes.float)
    if READY: lg = lg + ready_term
    lg = lg * tau * pmf + (pmf - 1) * 1e4                            # pointers only over incident factors
    out.append(lg)
    # replaced state: anchor * notebook * unitary(messages)
    zr, zi = unit(*cmul(*cmul(avr, avi, kr, ki), *refl(Pd, "uv", *unit(gr, gi))))
    # the notebook fires (no grad): the chosen factor's other vars all known
    ch = lg.detach().argmax(-1); ohc = onehot(ch, F)                   # (B, V, F)
    miss = (inc * (1 - known).unsqueeze(1)).sum(-1)                   # (B, F) unknown vars per factor
    missc = (ohc * miss.unsqueeze(1)).sum(-1) - (1 - known)
    fire = (dvf > 0) & (known == 0) & (missc <= 0.5)
    kt = fire.where(b + 1, kt); known = fire.where(1.0, known)
  return Tensor.stack(*out, dim=1)                                    # (B, NB, V, F)


def loss_fn(lg, tg, dv):
  lg = lg.contiguous(); m = lg.max(-1, keepdim=True).detach(); e = (lg - m).exp(); dvf = dv.cast(dtypes.float)
  num = m.squeeze(-1) + (e * tg.cast(dtypes.float).unsqueeze(1)).sum(-1).maximum(1e-30).log()
  den = m.squeeze(-1) + e.sum(-1).log()
  return (((den - num) * dvf.unsqueeze(1)).contiguous().sum() / (dvf.sum() * lg.shape[1])).contiguous()


def extras(arrs, prng):
  Pi = Tensor(prism(arrs)) if FORM != "NOPRISM" else None
  Pm = Tensor(placebo_perm(arrs, prng)) if FORM == "PLACEBO" else None
  return Pi, Pm


def tens(arrs, ids):
  return [Tensor(a.astype(np.int32)) if a.dtype in (np.int64, np.int32) else Tensor(a) for a in arrs], Tensor(ids.astype(np.int32))


EVAL_B = 256


def pack(arrs, ids, Pi, Pm):
  bt, idt = tens(arrs, ids); return bt + [idt] + ([Pi] if Pi is not None else []) + ([Pm] if Pm is not None else [])


def unpack(a):
  return list(a[:10]), a[10], (a[11] if FORM != "NOPRISM" else None), (a[-1] if FORM == "PLACEBO" else None)


def make_eval(Pd):
  @TinyJit
  def fwd_last(*a):
    bt, ids, Pi, Pm = unpack(a); return forward(Pd, bt, ids, Pi, Pm)[:, -1].contiguous().realize()
  return fwd_last


def score(fwd_last, items, prng, seed=0):
  """fixed (EVAL_B, 24, 24) shapes -> one eval JIT; the last chunk is padded by repeating items (only real rows are graded)."""
  rng = np.random.default_rng(10_000 + seed); ok = []
  for s0 in range(0, len(items), EVAL_B):
    its = items[s0:s0 + EVAL_B]; full = its + [its[k % len(its)] for k in range(EVAL_B - len(its))]
    arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = extras(arrs, prng)
    lg = fwd_last(*pack(arrs, ids, Pi, Pm)).numpy()[:len(its)]; ok += RD.score_plans(its, lg)
  return np.asarray(ok)


if __name__ == "__main__":
  train, shallow, mid, deep = RD.load_depth2(COV)
  Pd = init_params(SEED); params = list(Pd.values())
  for t in params: t.requires_grad = True
  opt = AdamW(params, lr=LR, weight_decay=0.01); npar = sum(int(np.prod(t.shape)) for t in params)
  rng, prng = np.random.default_rng(SEED), np.random.default_rng(1000 + SEED)
  fwd_last = make_eval(Pd)

  @TinyJit
  def step_fn(*a):
    bt, ids, Pi, Pm = unpack(a)
    with Tensor.train():
      opt.zero_grad(); lo = loss_fn(forward(Pd, bt, ids, Pi, Pm), bt[8], bt[9]); lo.backward()
      gn = Tensor.stack(*[(t.grad ** 2).sum() for t in params]).sum().sqrt(); coef = (1.0 / (gn + 1e-6)).minimum(1.0)
      ok = lo.isfinite()
      for t in params: t.grad = ok.where(t.grad * coef, 0.0)
      opt.step(); Tensor.realize(lo)
      return lo

  print(f"[pure] {TAG} form {FORM} | train {len(train)} | shallow {len(shallow)} mid {len(mid)} deep {len(deep)} | params {npar} | P {P} NB {NB} | {Tensor.zeros(1).device}", flush=True)
  t0 = time.time(); curve = []
  for step in range(1, STEPS + 1):
    its = [train[int(i)] for i in rng.integers(0, len(train), BATCH)]; arrs, ids = RD.batch(its, rng, fixed=True); Pi, Pm = extras(arrs, prng)
    lo = float(step_fn(*pack(arrs, ids, Pi, Pm)).numpy())
    if step % 500 == 0 or step == 20: print(f"[pure] {TAG} step {step} loss {lo:.4f} ({(time.time() - t0) / step:.3f} s/step cumulative)", flush=True)
    if step % 2000 == 0 or step == STEPS:
      s_, d_ = score(fwd_last, shallow, prng).mean(), score(fwd_last, deep, prng).mean()
      curve.append(dict(step=step, loss=lo, shallow=float(s_), deep=float(d_)))
      print(f"[pure] {TAG} step {step} loss {lo:.4f} SHALLOW {s_:.3f} DEEP {d_:.3f} ({time.time() - t0:.0f}s)", flush=True)
  S = {k: score(fwd_last, v, prng) for k, v in (("train", train), ("shallow", shallow), ("mid", mid), ("deep", deep))}
  bydepth = {d: float(np.mean([o for o, t in zip(S["deep"], deep) if t["depth"] == d])) for d in range(5, 10) if any(t["depth"] == d for t in deep)}
  np.savez(f".cache/rel_dsl_{TAG}_P.npz", **{k: v.numpy() for k, v in Pd.items()})
  json.dump(dict(tag=TAG, form=FORM, seed=SEED, cov=COV, params=npar, steps=STEPS, P=P, NB=NB, curve=curve, engine="tinygrad",
                 **{k: float(v.mean()) for k, v in S.items()}, **{k + "_per": [int(x) for x in v] for k, v in S.items()}, deep_by_depth=bydepth),
            open(f".cache/rel_dsl_{TAG}.json", "w"))
  print(f"[pure] {TAG} FINAL TRAIN {S['train'].mean():.3f} SHALLOW {S['shallow'].mean():.3f} MID {S['mid'].mean():.3f} DEEP {S['deep'].mean():.3f} | by depth "
        + " ".join(f"d{d} {v:.3f}" for d, v in bydepth.items()), flush=True)

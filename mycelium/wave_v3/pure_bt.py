"""The PURE BREATHING TRANSFORMER decoder for GSM8K step programs (docs/V3_PURE_BT_PREREG.md; Bryce's ruling 2026-12-12).

NO MLP, NO RoPE / learned position, NO residual stream, NO dot-product attention. Drop-in for GSM8KPointerReader (same inputs,
same loss, same non-oracle decode), reading the MLP-free student reader's states (the ruling covers the BT, not the reader).

Operational definition of "no dot product" (pinned, flagged to Bryce): learned content never meets learned content in a score.
Contents meet only by BINDING (elementwise complex product); every score is a cleanup against FROZEN clock codes (the prime stamps,
fixed op codes). Selection is message passing on a superposed bus, so it carries the bus's crosstalk (~1/sqrt(P)) by construction.

Organs (one at a time; the trees and the log-10 clock wait for a tree road, stated in the prereg):
  * PRIME CLOCK (when / address): every candidate slot n (180 text, 10 steps, 29 consts) is stamped sigma_n by coprime gears
    3,5,7,11,13 (carry-free, unique below 15,015 beats). Frozen.
  * T256 BUS: three superposed buses of packets sigma_n * c_n -- text numbers, the NOTEBOOK (prior steps), constants.
  * NOTEBOOK MESSAGES: a committed step's packet content = its op code * cert code * bundle(contents of the operands it consumed)
    (message passing: a result carries what it was made of). Placebo "pbt0": op * cert only (no message).
  * PHASE BINDING / CONJUGATE UNBIND: read = unbind the bus with conj(query) -> stamps; cleanup against frozen stamps -> pointer
    scores; second hop unbinds with conj(soft stamp) -> the selected CONTENT (address and message separated).
  * BREATHS: NB weight-tied breaths; the step state is REPLACED each breath (z <- unit(z0 * unit(M_r read))), never accumulated.
All complex maps are single linear maps (no hidden layer); the only nonlinearity is the unit-circle projection (the snap's mirror).
"""
from __future__ import annotations
import math
from typing import Tuple
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave_v3.gsm8k_mining import KMAX, N_CONSTS
from mycelium.wave_v3.romeo_gsm import GSM8KPointerReader, SEQ_PAD, PTR_DIM, N_OPS, _get_const
from mycelium.wave_v3.romeo_juliet import LayerNorm1D

PRIMES = (3, 5, 7, 11, 13)


def prime_stamp_angles(n_slots: int, p: int) -> np.ndarray:
  """(n_slots, p) angles: plane j runs gear q = PRIMES[j % 5] at harmonic h in 1..q-1 (cycled); slot n -> 2 pi h n / q."""
  ang = np.zeros((n_slots, p), dtype=np.float32)
  n = np.arange(n_slots, dtype=np.float64)
  for j in range(p):
    q = PRIMES[j % len(PRIMES)]
    h = 1 + (j // len(PRIMES)) % (q - 1)
    ang[:, j] = (2.0 * math.pi * h * n / q) % (2.0 * math.pi)
  return ang


def _cmul(ar, ai, br, bi): return ar * br - ai * bi, ar * bi + ai * br
def _cmulc(ar, ai, br, bi): return ar * br + ai * bi, ai * br - ar * bi            # a * conj(b)
def _unit(r, i, eps=1e-6):
  m = (r * r + i * i + eps).sqrt()
  return r / m, i / m


class _CLin:
  """Single complex linear map z -> M z (no hidden layer, no bias)."""
  def __init__(self, p: int):
    s = 1.0 / math.sqrt(2.0 * p)
    self.wr = Tensor.normal(p, p, mean=0.0, std=s, dtype=dtypes.float32)
    self.wi = Tensor.normal(p, p, mean=0.0, std=s, dtype=dtypes.float32)
  def __call__(self, zr, zi): return zr @ self.wr - zi @ self.wi, zr @ self.wi + zi @ self.wr


class _CRefl:
  """Unitary map with no dense matrix: k complex Householder reflections H = I - 2 v v^H / |v|^2, then a diagonal phase e^{i alpha}."""
  def __init__(self, p: int, k: int = 4):
    self.vr = Tensor.normal(k, p, mean=0.0, std=1.0, dtype=dtypes.float32)
    self.vi = Tensor.normal(k, p, mean=0.0, std=1.0, dtype=dtypes.float32)
    self.alpha = Tensor.uniform(p, low=-math.pi, high=math.pi, dtype=dtypes.float32)
    self.k = k
  def __call__(self, zr, zi):
    for j in range(self.k):
      vr, vi = self.vr[j], self.vi[j]
      c = 2.0 / ((vr * vr + vi * vi).sum() + 1e-6)
      ar = (zr * vr + zi * vi).sum(-1, keepdim=True); ai = (zi * vr - zr * vi).sum(-1, keepdim=True)   # a = v^H z
      zr, zi = zr - c * (vr * ar - vi * ai), zi - c * (vr * ai + vi * ar)
    return _cmul(zr, zi, self.alpha.cos(), self.alpha.sin())


N_SENT = 16   # sentence slots on the context bus (max sentence id in GSM8K-B is 12)


class PureBTDecoder:
  compute_loss = GSM8KPointerReader.compute_loss      # identical loss (op CE + valid-set marginal pointer NLL)

  def __init__(self, mode: str = "pbt", in_mode: str = "stu", p: int = 256, n_breaths: int = 3, dropout: float = 0.20, stu_dim: int = 2048):
    assert mode in ("pbt", "pbt0", "pbtr", "pbtd") and in_mode == "stu"
    self.mode, self.in_mode, self.p, self.nb, self.dropout = mode, in_mode, p, n_breaths, dropout
    self.messages = mode != "pbt0"
    self.ctx = mode in ("pbtr", "pbtd")      # the sentence CONTEXT BUS (U-Net collapse: one packet per sentence)
    self.refl = mode == "pbtr"               # the CANONICAL form: reflections + diagonal phases, no dense weight matrix
    self.stu_dim = stu_dim
    self.clean_read = False                  # AUTOPSY ONLY (inference): score candidates directly, no superposition cross terms
    u = lambda *s: Tensor.uniform(*s, low=-math.pi, high=math.pi, dtype=dtypes.float32)
    self.in_ln = LayerNorm1D(stu_dim)
    if self.refl:
      assert stu_dim % (2 * p) == 0
      self.in_v = Tensor.normal(16, stu_dim, mean=0.0, std=1.0, dtype=dtypes.float32)   # 16 real reflections of the reader state
    else:
      sc = 1.0 / math.sqrt(stu_dim)
      self.c_wr = Tensor.normal(stu_dim, p, mean=0.0, std=sc, dtype=dtypes.float32)   # reader state -> token content phasor
      self.c_wi = Tensor.normal(stu_dim, p, mean=0.0, std=sc, dtype=dtypes.float32)
    self.const_phi = u(N_CONSTS, p)          # constant contents
    self.prev_phi = u(N_OPS + 1, p)          # z0: previous op (0..4, BOS 5)
    self.nbop_phi = u(N_OPS + 1, p)          # notebook packet: the step's op
    self.cert_phi = u(3, p)                  # notebook packet: cert bits (valid, is_int, is_nonneg) bind phases
    self.m_q, self.m_r, self.m_a, self.m_b, self.m_o = ((_CRefl(p) if self.refl else _CLin(p)) for _ in range(5))
    self.log_tau = Tensor([math.log(10.0)] * 3, dtype=dtypes.float32)   # temperatures: context read, pointers, op

  def param_count(self) -> int:
    return int(sum(int(np.prod(t.shape)) for t in get_parameters(self)))

  # ---- frozen codes
  def _stamps(self, dev):
    a = prime_stamp_angles(PTR_DIM, self.p)
    return _get_const(f"pbt_sr{self.p}", np.cos(a).astype(np.float32), dev), _get_const(f"pbt_si{self.p}", np.sin(a).astype(np.float32), dev)

  def _ctx_stamps(self, dev):
    a = prime_stamp_angles(PTR_DIM + N_SENT, self.p)[PTR_DIM:]                 # sentence slots continue the prime clock
    return _get_const(f"pbt_xr{self.p}", np.cos(a).astype(np.float32), dev), _get_const(f"pbt_xi{self.p}", np.sin(a).astype(np.float32), dev)

  def _op_codes(self, dev):
    a = np.random.default_rng(20261212).uniform(-math.pi, math.pi, size=(N_OPS, self.p)).astype(np.float32)
    return _get_const(f"pbt_or{self.p}", np.cos(a), dev), _get_const(f"pbt_oi{self.p}", np.sin(a), dev)

  def _onehot(self, idx: Tensor, n: int, name: str):
    ar = _get_const(name, np.arange(n, dtype=np.int32), idx.device, dtype=dtypes.int32)
    return (idx.unsqueeze(-1) == ar).cast(dtypes.float32)

  # ---- the reader's states enter as content phasors (the BT reads; it does not re-encode the text)
  def encode_question(self, x_in: Tensor, is_num: Tensor, is_name: Tensor, pad_mask: Tensor) -> Tensor:
    x = self.in_ln(x_in)
    if self.dropout > 0.0: x = x.dropout(self.dropout)                  # regularize the READER side
    if self.refl:
      for j in range(self.in_v.shape[0]):                                 # x <- x - 2 v (v.x) / |v|^2
        v = self.in_v[j]
        x = x - (2.0 / ((v * v).sum() + 1e-6)) * (x * v).sum(-1, keepdim=True) * v
      b_, l_, d_ = x.shape
      x = x.reshape(b_, l_, d_ // (2 * self.p), 2 * self.p).sum(2)          # fixed fold: every coordinate lands on one plane
      cr, ci = _unit(x[..., :self.p], x[..., self.p:])
    else:
      cr, ci = _unit(x @ self.c_wr, x @ self.c_wi)
    return cr.cat(ci, dim=-1)                                             # (B, L, 2P)

  def _cleanup(self, ur, ui, sr, si):
    """Score every slot n of a bus read u (B, K, P) against the frozen stamps (n, P): Re<u, sigma_n> / P."""
    return (ur @ sr.transpose() + ui @ si.transpose()) * (1.0 / self.p)

  def decode_steps_from_mem(self, mem, pad_mask, num_mask, tok_ticks, step_ticks, prev_ops, prev_certs, consumed_tok, consumed_step,
                            sil_type=None) -> Tuple[Tensor, Tensor, Tensor]:
    assert sil_type is None
    b, l, _ = mem.shape
    p, dev = self.p, mem.device
    cr, ci = mem[:, :, :p], mem[:, :, p:]                                  # (B, L, P) token contents
    sr, si = self._stamps(dev)                                            # (219, P)
    s_tr, s_ti = sr[:SEQ_PAD], si[:SEQ_PAD]
    s_sr, s_si = sr[SEQ_PAD:SEQ_PAD + KMAX], si[SEQ_PAD:SEQ_PAD + KMAX]
    s_cr, s_ci = sr[SEQ_PAD + KMAX:], si[SEQ_PAD + KMAX:]

    # TEXT BUS: only number tokens go on the bus (B, P)
    nm = num_mask.unsqueeze(-1)
    pr, pi = _cmul(s_tr.unsqueeze(0), s_ti.unsqueeze(0), cr, ci)
    tb_r, tb_i = (pr * nm).sum(1), (pi * nm).sum(1)

    # CONST BUS (P,)
    ccr, cci = self.const_phi.cos(), self.const_phi.sin()
    q1, q2 = _cmul(s_cr, s_ci, ccr, cci)
    cb_r, cb_i = q1.sum(0), q2.sum(0)

    # NOTEBOOK: packet content of step j (j < k only is ever read; all inputs at index <= j+1 <= k: causal)
    po = self._onehot(prev_ops, N_OPS + 1, "pbt_ar6")                     # (B, K, 6)
    nb_r_list, nb_i_list = [], []
    for j in range(KMAX - 1):
      opr, opi = po[:, j + 1] @ self.nbop_phi.cos(), po[:, j + 1] @ self.nbop_phi.sin()
      cang = prev_certs[:, j + 1] @ self.cert_phi                         # bits bind as phase sums
      kr, ki = _cmul(opr, opi, cang.cos(), cang.sin())
      if self.messages:
        dct = (consumed_tok[:, j + 1] - consumed_tok[:, j]).unsqueeze(-1)  # operands this step consumed (first use)
        br_, bi_ = (dct * cr).sum(1), (dct * ci).sum(1)
        if j > 0:
          dcs = consumed_step[:, j + 1, :j] - consumed_step[:, j, :j]       # (B, j) earlier results it consumed
          br_ = br_ + (dcs.unsqueeze(-1) * Tensor.stack(*nb_r_list, dim=1)).sum(1)
          bi_ = bi_ + (dcs.unsqueeze(-1) * Tensor.stack(*nb_i_list, dim=1)).sum(1)
        br_, bi_ = _unit(br_, bi_)
        kr, ki = _cmul(kr, ki, br_, bi_)
      nb_r_list.append(kr); nb_i_list.append(ki)
    nc_r, nc_i = Tensor.stack(*nb_r_list, dim=1), Tensor.stack(*nb_i_list, dim=1)   # (B, K-1, P) contents of steps 0..K-2
    pk_r, pk_i = _cmul(s_sr[:KMAX - 1].unsqueeze(0), s_si[:KMAX - 1].unsqueeze(0), nc_r, nc_i)
    low = _get_const("pbt_low", np.tril(np.ones((KMAX, KMAX - 1), dtype=np.float32), k=-1), dev)   # step k sees j < k
    nbus_r, nbus_i = low.unsqueeze(0) @ pk_r, low.unsqueeze(0) @ pk_i     # (B, K, P)

    # masks over the 219 slots
    tok_bias = ((1.0 - num_mask) * -1e9).reshape(b, 1, l)
    step_bias = _get_const("pbt_prevmask", np.where(np.arange(KMAX)[:, None] > np.arange(KMAX)[None, :], 0.0, -1e9).astype(np.float32), dev)

    def bus_logits(qr, qi):
      """Unbind each bus with conj(q), clean up against its frozen stamps; (B, K, 219)."""
      if self.clean_read:   # the coherent term only: Re<c_n, q> / P per candidate
        dt = (qr @ cr.transpose(1, 2) + qi @ ci.transpose(1, 2)) * (1.0 / p)
        dn = (qr @ nc_r.cat(Tensor.zeros(b, 1, p), dim=1).transpose(1, 2) + qi @ nc_i.cat(Tensor.zeros(b, 1, p), dim=1).transpose(1, 2)) * (1.0 / p)
        dc = (qr @ ccr.transpose() + qi @ cci.transpose()) * (1.0 / p)
        return (dt + tok_bias).cat(dn + step_bias, dc, dim=-1)
      tr, ti = _cmulc(tb_r.unsqueeze(1), tb_i.unsqueeze(1), qr, qi)
      nr, ni = _cmulc(nbus_r, nbus_i, qr, qi)
      kr2, ki2 = _cmulc(cb_r.reshape(1, 1, p), cb_i.reshape(1, 1, p), qr, qi)
      return (self._cleanup(tr, ti, s_tr, s_ti) + tok_bias).cat(self._cleanup(nr, ni, s_sr, s_si) + step_bias,
                                                                 self._cleanup(kr2, ki2, s_cr, s_ci), dim=-1)

    all_r, all_i = tb_r.unsqueeze(1) + nbus_r + cb_r.reshape(1, 1, p), tb_i.unsqueeze(1) + nbus_i + cb_i.reshape(1, 1, p)
    tau = self.log_tau.exp()
    rd_sr, rd_si = sr, si
    if self.ctx:
      # CONTEXT BUS: each sentence collapses to ONE packet (the bundle of its tokens' contents), stamped by the prime clock
      memb = (tok_ticks.unsqueeze(-1) == _get_const("pbt_ar16", np.arange(N_SENT, dtype=np.float32), dev)).cast(dtypes.float32) * (1.0 - pad_mask).unsqueeze(-1)
      sx_r, sx_i = _unit(memb.transpose(1, 2) @ cr, memb.transpose(1, 2) @ ci)          # (B, 16, P)
      xr_, xi_ = self._ctx_stamps(dev)
      q1, q2 = _cmul(xr_.unsqueeze(0), xi_.unsqueeze(0), sx_r, sx_i)
      xb_r, xb_i = q1.sum(1), q2.sum(1)                                                  # (B, P)
      sent_bias = ((memb.sum(1) > 0).cast(dtypes.float32) - 1.0).reshape(b, 1, N_SENT) * 1e9
      all_r, all_i = all_r + xb_r.unsqueeze(1), all_i + xb_i.unsqueeze(1)
      rd_sr, rd_si = sr.cat(xr_, dim=0), si.cat(xi_, dim=0)

    # z0: the step's own stamp bound with its previous op (no learned position; the clock is the address)
    z0r, z0i = _cmul(s_sr.unsqueeze(0), s_si.unsqueeze(0), po @ self.prev_phi.cos(), po @ self.prev_phi.sin())
    zr, zi = z0r, z0i
    for _ in range(self.nb):                                              # weight-tied breaths; the state is replaced
      qr, qi = _unit(*self.m_q(zr, zi))
      lg = bus_logits(qr, qi)
      if self.ctx:
        ur, ui = _cmulc(xb_r.unsqueeze(1), xb_i.unsqueeze(1), qr, qi)
        lg = lg.cat(self._cleanup(ur, ui, xr_, xi_) + sent_bias, dim=-1)  # the breath may read a sentence (context), not only operands
      pctx = (lg * tau[0]).softmax(-1)                                    # which stamp to read
      hr, hi = pctx @ rd_sr, pctx @ rd_si                                 # soft stamp
      rr, ri = _cmulc(all_r, all_i, hr, hi)                               # second hop: unbind -> the selected CONTENT
      if self.clean_read:   # the selected content directly: sum_n p_n c_n (no cross terms)
        pt, pn, pc = pctx[..., :SEQ_PAD], pctx[..., SEQ_PAD:SEQ_PAD + KMAX - 1], pctx[..., SEQ_PAD + KMAX:PTR_DIM]
        rr = pt @ cr + pn @ nc_r + pc @ ccr; ri = pt @ ci + pn @ nc_i + pc @ cci
        if self.ctx: rr, ri = rr + pctx[..., PTR_DIM:] @ sx_r, ri + pctx[..., PTR_DIM:] @ sx_i
      mr, mi = _unit(*self.m_r(rr, ri))
      zr, zi = _unit(*_cmul(z0r, z0i, mr, mi))

    orr, oii = self._op_codes(dev)
    o_r, o_i = _unit(*self.m_o(zr, zi))
    op_logits = self._cleanup(o_r, o_i, orr, oii) * tau[2]
    ptr_a = bus_logits(*_unit(*self.m_a(zr, zi))) * tau[1]
    ptr_b = bus_logits(*_unit(*self.m_b(zr, zi))) * tau[1]
    return op_logits, ptr_a, ptr_b

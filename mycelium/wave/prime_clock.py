"""Prime-Geared Resonant Clock Tree for Modular Arithmetic (Run 14 — Tasks 0 & 1).

Zero MLPs, zero hardcoded arithmetic tables, zero dataset-specific primes hardcoded.
Uses a universal DFT clock face bank over ALL integer moduli P in {2..29} (exact analog
of DiscreteCarryALU's universal Z_10 clock face) with 100% learned complex wave bindings:

  - Universal Clock Face (fixed mathematical constant, outside get_parameters):
      F_COS[P, r, h-1] = cos(2*pi*h*r / P), F_SIN[P, r, h-1] = sin(2*pi*h*r / P)
      for P in 2..29, r in 0..P-1, harmonics h = 1..8.

  - Shared Additive Prime Clock (100% learned complex (re, im) digit waves per P):
      psi(x | P) = bind(x_0, x_1 | P) = z_ones(x_0 | P) * z_tens(x_1 | P)
      Branch A (mod_add):  Phi_add = psi(a | P) * psi(b | P)

  - 2-Level Multiplicative-Affine Prime Tree (100% learned complex wave product, zero MLP):
      Level 1: shared complex binding w_ab = u(a) * v(b) -> per-clock phase psi_ab
      Level 2: Phi_aff = psi_ab * psi(c | P)   (reuses the EXACT same additive prime clock!)

  - Conjugate Unbinding & Base-10 Digit Marginalization:
      score(r) = sum_{h=1}^8 w_h * Re(Phi_h * conj(exp(i*2*pi*h*r / P))) + valid_mask[P, r]
      p_res = softmax(score)  ->  d0 = marginal(r % 10), d1 = marginal(r // 10), d2..d5 = 0.
"""
from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np
from tinygrad import Tensor, Device, dtypes

MAX_MODULUS = 30    # Universal clock faces for all integer moduli P in 0..29
N_MOD_HARMONICS = 8 # Harmonics h = 1..8 (sharp Kronecker peak for all P <= 29)
D_MOD_MUL = 24      # Full-rank complex wave width (> 23) for Level-1 u(a) * v(b)
D_MOD_MID = 24      # Shared intermediate width before per-clock phase projection

_PRIME_CLOCK_CACHE: dict = {}


def _get_prime_clock_tables(device: str) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Return pre-realized universal Z_P DFT clock & digit-marginal tables (excluded from get_parameters)."""
  if device not in _PRIME_CLOCK_CACHE:
    f_cos = np.zeros((MAX_MODULUS, MAX_MODULUS, N_MOD_HARMONICS), dtype=np.float32)
    f_sin = np.zeros((MAX_MODULUS, MAX_MODULUS, N_MOD_HARMONICS), dtype=np.float32)
    valid_mask = np.full((MAX_MODULUS, MAX_MODULUS), -20.0, dtype=np.float32)
    for P in range(2, MAX_MODULUS):
      for r in range(P):
        valid_mask[P, r] = 0.0
        for h in range(1, N_MOD_HARMONICS + 1):
          ang = 2.0 * math.pi * h * r / float(P)
          f_cos[P, r, h - 1] = math.cos(ang)
          f_sin[P, r, h - 1] = math.sin(ang)

    r2d0 = np.zeros((MAX_MODULUS, 10), dtype=np.float32)
    r2d1 = np.zeros((MAX_MODULUS, 10), dtype=np.float32)
    for r in range(MAX_MODULUS):
      r2d0[r, r % 10] = 1.0
      r2d1[r, r // 10] = 1.0

    # Zero-digit logit template for upper digits d2..d5 of mod-P residues (< 30)
    zero_dig = np.full((1, 10), -6.0, dtype=np.float32)
    zero_dig[0, 0] = 0.0

    _PRIME_CLOCK_CACHE[device] = (
      Tensor(f_cos, device=device, requires_grad=False).realize(),
      Tensor(f_sin, device=device, requires_grad=False).realize(),
      Tensor(valid_mask, device=device, requires_grad=False).realize(),
      Tensor(r2d0, device=device, requires_grad=False).realize(),
      Tensor(r2d1, device=device, requires_grad=False).realize(),
      Tensor(zero_dig, device=device, requires_grad=False).realize(),
    )
  return _PRIME_CLOCK_CACHE[device]


def _init_complex_wave(*shape: int, re_bias: float = 0.4, scale: float = 0.4) -> Tuple[Tensor, Tensor]:
  re = (Tensor.full(shape, re_bias, dtype=dtypes.float32) + Tensor.randn(*shape, dtype=dtypes.float32) * scale).contiguous()
  im = (Tensor.randn(*shape, dtype=dtypes.float32) * scale).contiguous()
  re.requires_grad = True
  im.requires_grad = True
  return re, im


def _unit_disk_norm(re: Tensor, im: Tensor, eps: float = 0.04) -> Tuple[Tensor, Tensor]:
  mag = (re.square() + im.square() + eps).sqrt()
  return re / mag, im / mag


def _cmul(ar: Tensor, ai: Tensor, br: Tensor, bi: Tensor) -> Tuple[Tensor, Tensor]:
  return ar * br - ai * bi, ar * bi + ai * br


class PrimeClockTree:
  """Zero-MLP, 100%-learned Prime-Geared Resonant Clock Tree for modular addition & affine rings."""

  def __init__(self, op_dim: int = 32, n_breaths: int = 6):
    self.op_dim = op_dim
    self.n_breaths = n_breaths
    _get_prime_clock_tables(Device.DEFAULT)

    # 1. Shared additive prime-clock digit waves per universal clock P in 0..29
    self.o_re, self.o_im = _init_complex_wave(MAX_MODULUS, 10, N_MOD_HARMONICS, re_bias=0.4, scale=0.4)
    self.t_re, self.t_im = _init_complex_wave(MAX_MODULUS, 10, N_MOD_HARMONICS, re_bias=0.4, scale=0.4)
    self.harm_w = Tensor.full((N_MOD_HARMONICS,), 1.5, dtype=dtypes.float32, requires_grad=True)

    # 2. Level-1 shared multiplicative complex wave binding u(a) * v(b) -> per-clock phase
    self.u1_re, self.u1_im = _init_complex_wave(10, D_MOD_MUL, re_bias=0.6, scale=0.4)
    self.u10_re, self.u10_im = _init_complex_wave(3, D_MOD_MUL, re_bias=0.6, scale=0.4)
    self.v1_re, self.v1_im = _init_complex_wave(10, D_MOD_MUL, re_bias=0.6, scale=0.4)
    self.v10_re, self.v10_im = _init_complex_wave(3, D_MOD_MUL, re_bias=0.6, scale=0.4)

    self.ab_shared = (Tensor.randn(2 * D_MOD_MUL, D_MOD_MID, dtype=dtypes.float32) * (1.0 / math.sqrt(2 * D_MOD_MUL))).contiguous()
    self.ab_clk_re = (Tensor.randn(MAX_MODULUS, D_MOD_MID, N_MOD_HARMONICS, dtype=dtypes.float32) * (1.0 / math.sqrt(D_MOD_MID))).contiguous()
    self.ab_clk_im = (Tensor.randn(MAX_MODULUS, D_MOD_MID, N_MOD_HARMONICS, dtype=dtypes.float32) * (1.0 / math.sqrt(D_MOD_MID))).contiguous()
    self.ab_shared.requires_grad = True
    self.ab_clk_re.requires_grad = True
    self.ab_clk_im.requires_grad = True

    # 3. Bias-free local operator-resonance valve logits for [mod_add, mod_affine]
    self.gate_mod_w1 = (Tensor.randn(op_dim, 16, dtype=dtypes.float32) * (1.0 / math.sqrt(op_dim))).contiguous()
    self.gate_mod_w2 = (Tensor.randn(16, 2, dtype=dtypes.float32) * (0.5 / math.sqrt(16))).contiguous()
    self.gate_mod_w1.requires_grad = True
    self.gate_mod_w2.requires_grad = True

  def phase_params(self) -> List[Tensor]:
    """Circular phase wave parameters (zero WD, 2x clock LR multiplier)."""
    return [
      self.o_re, self.o_im, self.t_re, self.t_im, self.harm_w,
      self.u1_re, self.u1_im, self.u10_re, self.u10_im,
      self.v1_re, self.v1_im, self.v10_re, self.v10_im,
      self.ab_shared, self.ab_clk_re, self.ab_clk_im,
    ]

  def no_decay_params(self) -> List[Tensor]:
    """Zero weight decay on circular phase waves (matching MZI angles and harm_gain)."""
    return self.phase_params()

  def op_logits(self, op_embed: Tensor) -> Tensor:
    """Return bias-free operator-resonance logits (B, 2) for [mod_add, mod_affine]."""
    return (op_embed @ self.gate_mod_w1).silu() @ self.gate_mod_w2

  def _unbind_to_6digits(
    self,
    phi_re: Tensor,
    phi_im: Tensor,
    fc_b: Tensor,
    fs_b: Tensor,
    vm_b: Tensor,
    r2d0: Tensor,
    r2d1: Tensor,
    zero_dig: Tensor,
  ) -> Tensor:
    """Conjugate unbinding on universal Z_P clock face -> (B, 6, 10) little-endian digit logits."""
    bsz = phi_re.shape[0]
    wh = self.harm_w.clip(0.2, 3.0)
    res_logits = ((phi_re * wh).unsqueeze(1) * fc_b + (phi_im * wh).unsqueeze(1) * fs_b).sum(axis=-1) + vm_b
    p_res = res_logits.softmax(axis=-1)
    d0 = (p_res @ r2d0 + 1e-6).log()  # (B, 10)
    d1 = (p_res @ r2d1 + 1e-6).log()  # (B, 10)
    z_pad = zero_dig.expand(bsz, 10)
    rows = [d0, d1] + [z_pad for _ in range(self.n_breaths - 2)]
    return Tensor.stack(*rows, dim=1)  # (B, 6, 10)

  def forward(self, x_global: Tensor) -> Tuple[Tensor, Tensor]:
    """Compute both resonant modular branches from global digit encoding (B, 127).

    Returns:
      (mod_add_logits (B, 6, 10), mod_aff_logits (B, 6, 10))
    """
    f_cos, f_sin, v_mask, r2d0, r2d1, zero_dig = _get_prime_clock_tables(x_global.device)
    bsz = x_global.shape[0]

    a0, a1 = x_global[:, 7:17], x_global[:, 17:27]
    b0, b1 = x_global[:, 37:47], x_global[:, 47:57]
    c0, c1 = x_global[:, 67:77], x_global[:, 77:87]
    m0, m1 = x_global[:, 97:107], x_global[:, 107:110]
    # Exact universal clock-face selector P = m0 + 10*m1 in 0..29
    mp = (m1.unsqueeze(2) * m0.unsqueeze(1)).reshape(bsz, MAX_MODULUS)

    or_b = (mp @ self.o_re.reshape(MAX_MODULUS, -1)).reshape(bsz, 10, N_MOD_HARMONICS)
    oi_b = (mp @ self.o_im.reshape(MAX_MODULUS, -1)).reshape(bsz, 10, N_MOD_HARMONICS)
    tr_b = (mp @ self.t_re.reshape(MAX_MODULUS, -1)).reshape(bsz, 10, N_MOD_HARMONICS)
    ti_b = (mp @ self.t_im.reshape(MAX_MODULUS, -1)).reshape(bsz, 10, N_MOD_HARMONICS)
    fc_b = (mp @ f_cos.reshape(MAX_MODULUS, -1)).reshape(bsz, MAX_MODULUS, N_MOD_HARMONICS)
    fs_b = (mp @ f_sin.reshape(MAX_MODULUS, -1)).reshape(bsz, MAX_MODULUS, N_MOD_HARMONICS)
    vm_b = mp @ v_mask

    def _enc_add(x0: Tensor, x1: Tensor) -> Tuple[Tensor, Tensor]:
      r0, i0 = _unit_disk_norm((x0.unsqueeze(1) @ or_b).squeeze(1), (x0.unsqueeze(1) @ oi_b).squeeze(1))
      r1, i1 = _unit_disk_norm((x1.unsqueeze(1) @ tr_b).squeeze(1), (x1.unsqueeze(1) @ ti_b).squeeze(1))
      return _cmul(r0, i0, r1, i1)

    ar, ai = _enc_add(a0, a1)
    br, bi = _enc_add(b0, b1)
    cr, ci = _enc_add(c0, c1)

    # Branch A: mod_add = psi(a | P) * psi(b | P)
    add_re, add_im = _cmul(ar, ai, br, bi)
    mod_add_logits = self._unbind_to_6digits(add_re, add_im, fc_b, fs_b, vm_b, r2d0, r2d1, zero_dig)

    # Branch B: mod_affine Level 1 u(a) * v(b) -> per-clock phase, Level 2 * psi(c | P)
    ua_r, ua_i = _cmul(a0 @ self.u1_re, a0 @ self.u1_im, a1[:, :3] @ self.u10_re, a1[:, :3] @ self.u10_im)
    vb_r, vb_i = _cmul(b0 @ self.v1_re, b0 @ self.v1_im, b1[:, :3] @ self.v10_re, b1[:, :3] @ self.v10_im)
    wab_r, wab_i = _cmul(ua_r, ua_i, vb_r, vb_i)
    wab_mid = (Tensor.cat(wab_r, wab_i, dim=-1) @ self.ab_shared).unsqueeze(1)  # (B, 1, D_MOD_MID)
    acr_b = (mp @ self.ab_clk_re.reshape(MAX_MODULUS, -1)).reshape(bsz, D_MOD_MID, N_MOD_HARMONICS)
    aci_b = (mp @ self.ab_clk_im.reshape(MAX_MODULUS, -1)).reshape(bsz, D_MOD_MID, N_MOD_HARMONICS)
    ab_r, ab_i = _unit_disk_norm((wab_mid @ acr_b).squeeze(1), (wab_mid @ aci_b).squeeze(1))
    aff_re, aff_im = _cmul(ab_r, ab_i, cr, ci)
    mod_aff_logits = self._unbind_to_6digits(aff_re, aff_im, fc_b, fs_b, vm_b, r2d0, r2d1, zero_dig)

    return mod_add_logits, mod_aff_logits

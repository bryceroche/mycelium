"""Gated Keyed Carry Register with 5-Harmonic Z_10 Phase Binding & Conjugate Unbinding (Run 7).

Replaces Run 6's carry-digit MLP (which tried to memorize the (local_sum, carry) SQL
cross-join and stalled on d1 despite 99.1% carry accuracy) with pure Concept x
Transformation wave rotation on the 5-harmonic Z_10 Fourier clock (m = 1..5):

  - Concept (local column ones digit):
      Decoded directly from the Beat-4 complex wave state z_norm (NO carry input,
      NO cross-join MLP) into 5 complex harmonic phasors psi_m in C (m = 1..5),
      soft-normalized onto the unit disk.
  - Transformation (grounded discrete carry rotation):
      T_m(r_k) = sum_{c=0}^{31} r_k[c] * exp(i * 2*pi*m*(c mod 10) / 10)
      Rotates all 5 clocks simultaneously by carry_in mod 10.
  - Phase Binding (complex multiplication):
      phi_m = psi_m * T_m(r_k)   -> adds angles mod 10 across all 5 harmonics at once.
  - Conjugate Unbinding (Hermitian clock readout):
      logit(d) = sum_{m=1}^{5} w_m * Re(phi_m * conj(exp(i * 2*pi*m*d / 10)))
      With Parseval weights [2, 2, 2, 2, 1], this forms an exact Kronecker delta on Z_10
      (+1 on the true digit, 0 on all 9 wrong digits) with zero lookup-table memorization.
  - Logit-space residual coupling in WaveV23Solver:
      digit_logits = wave_digit_logits + g_alu * carry_digit_logits
      (gate_b = -3.5 -> ~3% initial valve so the main Wave core spools up unchoked).
"""
from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np
from tinygrad import Tensor, Device, dtypes
from mycelium.wave.complex_tensor import ComplexTensor

CARRY_STATES = 32   # Discrete carry keys 0..31 (covers max 3x3 mul carry = 26 < 32)
KEY_DIM = 32        # Compressed carry key message width
N_HARMONICS = 5     # Exact Z_10 Fourier harmonics m = 1, 2, 3, 4, 5 (10 = 2 x 5)

_Z10_CLOCK_CACHE: dict = {}


def _get_z10_clock_tables(device: str) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Return pre-realized Z_10 harmonic clock & e_0 tables on `device` (outside get_parameters)."""
  if device not in _Z10_CLOCK_CACHE:
    init_carry = np.zeros((1, CARRY_STATES), dtype=np.float32)
    init_carry[0, 0] = 1.0

    # Carry transformation phasors: C_COS[c, m-1] = cos(2*pi*m*(c % 10)/10), shape (32, 5)
    c_cos = np.zeros((CARRY_STATES, N_HARMONICS), dtype=np.float32)
    c_sin = np.zeros((CARRY_STATES, N_HARMONICS), dtype=np.float32)
    for c in range(CARRY_STATES):
      c10 = c % 10
      for m in range(1, N_HARMONICS + 1):
        ang = 2.0 * math.pi * m * c10 / 10.0
        c_cos[c, m - 1] = math.cos(ang)
        c_sin[c, m - 1] = math.sin(ang)

    # Conjugate unbinding clock basis: D_COS[m-1, d] = cos(2*pi*m*d/10), shape (5, 10)
    d_cos = np.zeros((N_HARMONICS, 10), dtype=np.float32)
    d_sin = np.zeros((N_HARMONICS, 10), dtype=np.float32)
    for m in range(1, N_HARMONICS + 1):
      for d in range(10):
        ang = 2.0 * math.pi * m * d / 10.0
        d_cos[m - 1, d] = math.cos(ang)
        d_sin[m - 1, d] = math.sin(ang)

    _Z10_CLOCK_CACHE[device] = (
      Tensor(init_carry, device=device, requires_grad=False).realize(),
      Tensor(c_cos, device=device, requires_grad=False).realize(),
      Tensor(c_sin, device=device, requires_grad=False).realize(),
      Tensor(d_cos, device=device, requires_grad=False).realize(),
      Tensor(d_sin, device=device, requires_grad=False).realize(),
    )
  return _Z10_CLOCK_CACHE[device]


def _rms_norm_complex_feat(z: ComplexTensor, eps: float = 1e-6) -> Tensor:
  """Return AGC-decoupled normalized [z.re, z.im] of shape (B, 2D)."""
  rms = (z.abs2().mean(axis=-1, keepdim=True) + eps).sqrt()
  return Tensor.cat(z.re / rms, z.im / rms, dim=-1)


class DiscreteCarryALU:
  """Keyed carry register with 5-harmonic Z_10 Phase Binding & Conjugate Unbinding."""

  def __init__(
    self,
    dim: int,
    op_dim: int,
    hidden_dim: int = 64,
    key_dim: int = KEY_DIM,
    gate_bias_init: float = -3.5,
    init_sharpness: float = 1.5,
  ):
    self.dim = dim
    self.op_dim = op_dim
    self.hidden_dim = hidden_dim
    self.key_dim = key_dim
    self.gate_bias_init = float(gate_bias_init)

    # Pre-warm Z_10 clock & e_0 constants on active device (module cache, outside self.__dict__)
    _get_z10_clock_tables(Device.DEFAULT)

    # 1. Compressed carry key codebook (32 discrete keys -> key_dim message for carry transition)
    self.carry_keys = (Tensor.randn(CARRY_STATES, key_dim, dtype=dtypes.float32) * 0.7).contiguous()
    self.carry_keys.requires_grad = True

    # 2. Digital -> Wave: gentle complex carry-in key injection (32 -> D complex, gated by prev_alu_gate)
    c_scale = 0.20 / math.sqrt(dim)
    self.carry_in_re = (Tensor.randn(CARRY_STATES, dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.carry_in_im = (Tensor.randn(CARRY_STATES, dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.carry_in_re.requires_grad = True
    self.carry_in_im.requires_grad = True

    # 3. Carry-out state predictor r_k -> r_{k+1} (proven 99.1% carry accuracy in Run 6)
    in_w = 2 * dim + key_dim
    s1 = 1.0 / math.sqrt(in_w)
    s2 = 1.0 / math.sqrt(hidden_dim)
    self.dec_w1 = (Tensor.randn(in_w, hidden_dim, dtype=dtypes.float32) * s1).contiguous()
    self.dec_b1 = Tensor.zeros(hidden_dim, dtype=dtypes.float32, requires_grad=True)
    self.dec_w1.requires_grad = True

    self.carry_w = (Tensor.randn(hidden_dim, CARRY_STATES, dtype=dtypes.float32) * s2).contiguous()
    self.carry_b = Tensor.zeros(CARRY_STATES, dtype=dtypes.float32, requires_grad=True)
    self.carry_w.requires_grad = True
    self.log_sharp = Tensor.full((1,), math.log(max(init_sharpness, 0.5)), dtype=dtypes.float32, requires_grad=True)

    # 4. Pure 5-Harmonic Concept Decoder from z_norm ALONE (ZERO carry input, ZERO cross-join MLP)
    c_in = 2 * dim
    cs = 1.0 / math.sqrt(c_in)
    self.concept_re_w = (Tensor.randn(c_in, N_HARMONICS, dtype=dtypes.float32) * cs).contiguous()
    self.concept_im_w = (Tensor.randn(c_in, N_HARMONICS, dtype=dtypes.float32) * cs).contiguous()
    self.concept_re_b = Tensor.zeros(N_HARMONICS, dtype=dtypes.float32, requires_grad=True)
    self.concept_im_b = Tensor.zeros(N_HARMONICS, dtype=dtypes.float32, requires_grad=True)
    self.concept_re_w.requires_grad = True
    self.concept_im_w.requires_grad = True

    # Learned Parseval harmonic gains (initialized in exact 2:2:2:2:1 Z_10 Kronecker delta ratio)
    self.harm_gain = Tensor(np.array([1.5, 1.5, 1.5, 1.5, 0.75], dtype=np.float32), requires_grad=True)

    # 5. Local-resonance valve g_alu in [0, 1] with ZERO shared global bias (prevents cross-task leak!)
    # Operator resonance: bias-free 2-layer projection of orthogonal op_embed -> independent per-op control
    # Local breath modulation: linear projection of [z_norm, carry_msg_prev]
    # Fixed closed floor (gate_bias_init = -3.5 -> ~2.9%): only opens where local resonance earns it
    self.gate_op_w1 = (Tensor.randn(op_dim, 16, dtype=dtypes.float32) * (1.0 / math.sqrt(op_dim))).contiguous()
    self.gate_op_w2 = (Tensor.randn(16, 1, dtype=dtypes.float32) * (0.5 / math.sqrt(16))).contiguous()
    loc_in = 2 * dim + key_dim
    self.gate_loc_w = (Tensor.randn(loc_in, 1, dtype=dtypes.float32) * (0.25 / math.sqrt(loc_in))).contiguous()
    self.gate_op_w1.requires_grad = True
    self.gate_op_w2.requires_grad = True
    self.gate_loc_w.requires_grad = True

  def no_decay_params(self) -> List[Tensor]:
    return [
      self.dec_b1,
      self.carry_b,
      self.concept_re_b,
      self.concept_im_b,
      self.harm_gain,
      self.log_sharp,
    ]

  def sharpness(self) -> Tensor:
    """Positive inverse-temperature compression dial bounded in [0.5, 8.2]."""
    return self.log_sharp.clip(-0.7, 2.1).exp()

  def init_register(self, batch_size: int) -> Tensor:
    """Exact one-hot zero carry register r_0 = e_0 of shape (B, 32)."""
    init_carry, _, _, _, _ = _get_z10_clock_tables(self.dec_w1.device)
    return init_carry.expand(batch_size, CARRY_STATES)

  def embed_carry(self, r_k: Tensor) -> ComplexTensor:
    """Project discrete carry key distribution r_k (B, 32) into complex wave injection (B, D)."""
    return ComplexTensor(r_k @ self.carry_in_re, r_k @ self.carry_in_im)

  def phase_bind_unbind_digit(self, z_feat: Tensor, r_k: Tensor) -> Tensor:
    """Pure 5-harmonic Z_10 Phase Binding (Concept x Transformation) + Conjugate Unbinding.

    Args:
      z_feat: AGC-decoupled normalized wave state [z_norm.re, z_norm.im] of shape (B, 2D)
      r_k:    Incoming discrete carry register distribution of shape (B, 32)

    Returns:
      carry_digit_logits of shape (B, 10)
    """
    _, c_cos, c_sin, d_cos, d_sin = _get_z10_clock_tables(z_feat.device)

    # 1. Concept: local column ones-digit wave across 5 harmonics (decoded from z_norm alone)
    psi_re_raw = z_feat @ self.concept_re_w + self.concept_re_b  # (B, 5)
    psi_im_raw = z_feat @ self.concept_im_w + self.concept_im_b  # (B, 5)
    mag = (psi_re_raw.square() + psi_im_raw.square() + 0.25).sqrt()
    psi_re = psi_re_raw / mag
    psi_im = psi_im_raw / mag

    # 2. Transformation: carry_in mod 10 rotation across all 5 clocks
    t_re = r_k @ c_cos  # (B, 5)
    t_im = r_k @ c_sin  # (B, 5)

    # 3. Phase Binding: complex multiply phi = psi * T(r_k) -> adds angles mod 10
    phi_re = psi_re * t_re - psi_im * t_im  # (B, 5)
    phi_im = psi_re * t_im + psi_im * t_re  # (B, 5)

    # 4. Conjugate Unbinding: Re(phi * conj(exp(i*2*pi*m*d/10))) = phi_re*cos + phi_im*sin
    # Bounded harmonic gains [0.5, 2.5]: plenty sharp for Z_10 (>99.9% softmax) without yelling over shared wave core z
    w_h = self.harm_gain.clip(0.5, 2.5)  # (5,)
    return (phi_re * w_h) @ d_cos + (phi_im * w_h) @ d_sin  # (B, 10)

  def step(
    self,
    z: ComplexTensor,
    op_embed: Tensor,
    r_k: Tensor,
  ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Execute one breath of carry state update + 5-harmonic Phase Binding readout at Beat 4.

    Returns:
      (carry_digit_logits (B, 10), r_next (B, 32), g_alu (B, 1), carry_logits (B, 32), carry_logits_det (B, 32))
    """
    z_feat = _rms_norm_complex_feat(z)            # (B, 2D)
    carry_msg = r_k @ self.carry_keys             # (B, key_dim)

    # Next-breath discrete carry register transition r_k -> r_{k+1}
    joint = Tensor.cat(z_feat, carry_msg, dim=-1)
    h = (joint @ self.dec_w1 + self.dec_b1).silu()
    carry_logits = h @ self.carry_w + self.carry_b
    r_next = (carry_logits * self.sharpness()).softmax(axis=-1)

    # Detached-z carry logits for non-mul zero-pin (pins carry head to e_0 without perturbing algebra z)
    joint_det = Tensor.cat(z_feat.detach(), carry_msg.detach(), dim=-1)
    carry_logits_det = (joint_det @ self.dec_w1 + self.dec_b1).silu() @ self.carry_w + self.carry_b

    # Zero-MLP digit readout via 5-harmonic Phase Binding + Conjugate Unbinding
    carry_digit_logits = self.phase_bind_unbind_digit(z_feat, r_k)

    # Local-resonance valve g_alu in [0, 1] (detached local feat so valve sparsity never perturbs wave core z)
    op_res = (op_embed @ self.gate_op_w1).silu() @ self.gate_op_w2
    loc_res = Tensor.cat(z_feat.detach(), carry_msg.detach(), dim=-1) @ self.gate_loc_w
    g_alu = (op_res + loc_res + self.gate_bias_init).sigmoid()
    return carry_digit_logits, r_next, g_alu, carry_logits, carry_logits_det

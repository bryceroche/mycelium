"""Inverse-Transformation Wave Tree for Signed Linear Equations (Run 15 — Task 2).

Solves a * x + b = c for signed integer x via pure learned affine-group inversion
T_{a,b}^{-1}(c) = inv(a) * (alpha_c * v(c) + alpha_b * v(b)) — ZERO MLPs, ZERO
hardcoded base-10 place values (1, 10, 100), ZERO hardcoded 1/a reciprocals!

  - Shared 10-digit amplitude vector w_dig (10) x 3 learned place scales [p0, p1, p2]
    x learned sign polarity s_fac (2) -> signed wave amplitudes v(b), v(c).
  - Inverse Translation (destructive wave superposition): v_diff = alpha_c * v(c) + alpha_b * v(b).
  - Inverse Scaling (conjugate/inverse unbinding of a): s_x = v_diff * w_inv_a(a).
  - Universal Signed Integer Quantization over k in {-50..+50} (101 integer slots, Laplace kernel):
      p_x = softmax(-gamma * sqrt((s_x - k)^2 + eps))
      Marginalizes cleanly onto sign_logits (k < 0 vs k >= 0) and little-endian digits d0..d5.

Total learned physics parameters: 28 (+ bias-free operator-resonance valve).
"""
from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np
from tinygrad import Tensor, Device, dtypes

X_MIN = -50
X_MAX = 50
N_X_SLOTS = X_MAX - X_MIN + 1  # 101 universal signed integer slots {-50..+50}

_INV_LIN_CACHE: dict = {}


def _get_inv_linear_tables(device: str) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Return pre-realized universal signed-integer slot & digit-marginal tables (outside get_parameters)."""
  if device not in _INV_LIN_CACHE:
    x_centers = np.arange(X_MIN, X_MAX + 1, dtype=np.float32).reshape(1, N_X_SLOTS)
    x2d0 = np.zeros((N_X_SLOTS, 10), dtype=np.float32)
    x2d1 = np.zeros((N_X_SLOTS, 10), dtype=np.float32)
    x2sgn = np.zeros((N_X_SLOTS, 2), dtype=np.float32)
    for i, xv in enumerate(range(X_MIN, X_MAX + 1)):
      x2d0[i, abs(xv) % 10] = 1.0
      x2d1[i, (abs(xv) // 10) % 10] = 1.0
      x2sgn[i, 1 if xv < 0 else 0] = 1.0
    zero_dig = np.full((1, 10), -6.0, dtype=np.float32)
    zero_dig[0, 0] = 0.0

    _INV_LIN_CACHE[device] = (
      Tensor(x_centers, device=device, requires_grad=False).realize(),
      Tensor(x2d0, device=device, requires_grad=False).realize(),
      Tensor(x2d1, device=device, requires_grad=False).realize(),
      Tensor(x2sgn, device=device, requires_grad=False).realize(),
      Tensor(zero_dig, device=device, requires_grad=False).realize(),
    )
  return _INV_LIN_CACHE[device]


class InverseLinearTree:
  """28-parameter zero-MLP inverse affine transformation tree for signed linear equations."""

  def __init__(self, op_dim: int = 32, n_breaths: int = 6):
    self.op_dim = op_dim
    self.n_breaths = n_breaths
    _get_inv_linear_tables(Device.DEFAULT)

    # 1. Shared 10-digit amplitude vector + 3 learned place-value scales + 2 sign polarities (zero hardcoded 1/10/100!)
    self.w_dig = (Tensor.randn(10, 1, dtype=dtypes.float32) * 0.1).contiguous()
    self.p_scale = Tensor(np.array([0.5, 2.0, 10.0], dtype=np.float32), requires_grad=True)
    self.s_fac = Tensor(np.array([1.0, -1.0], dtype=np.float32), requires_grad=True)
    self.w_dig.requires_grad = True

    # 2. Learned inverse translation weights [alpha_c, alpha_b] & inverse scaling w_inv_a (zero hardcoded 1/a!)
    self.alpha_cb = Tensor(np.array([1.0, -1.0], dtype=np.float32), requires_grad=True)
    self.w_inv_a = (Tensor.full((10, 1), 1.0, dtype=dtypes.float32) + Tensor.randn(10, 1, dtype=dtypes.float32) * 0.05).contiguous()
    self.w_inv_a.requires_grad = True

    # 3. Learned Laplace quantization sharpness gamma (bounded [1.0, 20.0] for crisp integer peaks)
    self.log_gamma = Tensor.full((1,), math.log(2.0), dtype=dtypes.float32, requires_grad=True)

    # 4. Bias-free local operator-resonance valve logit for linear_eq
    self.gate_lin_w1 = (Tensor.randn(op_dim, 16, dtype=dtypes.float32) * (1.0 / math.sqrt(op_dim))).contiguous()
    self.gate_lin_w2 = (Tensor.randn(16, 1, dtype=dtypes.float32) * (0.5 / math.sqrt(16))).contiguous()
    self.gate_lin_w1.requires_grad = True
    self.gate_lin_w2.requires_grad = True

  def wave_params(self) -> List[Tensor]:
    """28 inverse-wave parameters (zero WD, elevated LR multiplier)."""
    return [self.w_dig, self.p_scale, self.s_fac, self.alpha_cb, self.w_inv_a, self.log_gamma]

  def no_decay_params(self) -> List[Tensor]:
    return self.wave_params()

  def op_logit(self, op_embed: Tensor) -> Tensor:
    """Return bias-free operator-resonance logit (B, 1) for the inverse linear tree."""
    return (op_embed @ self.gate_lin_w1).silu() @ self.gate_lin_w2

  def forward(self, x_global: Tensor) -> Tuple[Tensor, Tensor]:
    """Compute signed digit & sign logits from global encoding (B, 127).

    Returns:
      (lin_digit_logits (B, 6, 10), lin_sign_logits (B, 2))
    """
    x_centers, x2d0, x2d1, x2sgn, zero_dig = _get_inv_linear_tables(x_global.device)
    bsz = x_global.shape[0]

    a0 = x_global[:, 7:17]
    sb, sc = x_global[:, 5:6], x_global[:, 6:7]
    b0, b1 = x_global[:, 37:47], x_global[:, 47:57]
    c0, c1, c2 = x_global[:, 67:77], x_global[:, 77:87], x_global[:, 87:97]

    pol_b = (1.0 - sb) * self.s_fac[0] + sb * self.s_fac[1]
    pol_c = (1.0 - sc) * self.s_fac[0] + sc * self.s_fac[1]
    vb = pol_b * (self.p_scale[0] * (b0 @ self.w_dig) + self.p_scale[1] * (b1 @ self.w_dig))
    vc = pol_c * (self.p_scale[0] * (c0 @ self.w_dig) + self.p_scale[1] * (c1 @ self.w_dig) + self.p_scale[2] * (c2 @ self.w_dig))

    # Inverse affine transformation: T_{a,b}^{-1}(c) = inv(a) * (alpha_c * v(c) + alpha_b * v(b))
    sx = (self.alpha_cb[0] * vc + self.alpha_cb[1] * vb) * (a0 @ self.w_inv_a)  # (B, 1)
    gam = self.log_gamma.clip(0.0, 3.0).exp()  # [1.0, 20.1]
    px = (-gam * ((sx - x_centers).square() + 0.01).sqrt()).softmax(axis=-1)   # (B, 101)

    d0 = (px @ x2d0 + 1e-6).log()     # (B, 10)
    d1 = (px @ x2d1 + 1e-6).log()     # (B, 10)
    z_pad = zero_dig.expand(bsz, 10)
    rows = [d0, d1] + [z_pad for _ in range(self.n_breaths - 2)]
    lin_digit_logits = Tensor.stack(*rows, dim=1)  # (B, 6, 10)
    lin_sign_logits = (px @ x2sgn + 1e-6).log()    # (B, 2)
    return lin_digit_logits, lin_sign_logits

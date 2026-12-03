"""Complex-aware optimizers for Mycelium Wave (V2.3).

1. ComplexMuon: Newton-Schulz orthogonalization on G G^H for 2D complex weights.
2. ComplexCoupledAdamW: Shared variance v_t = beta2 * v_{t-1} + (1 - beta2) * |g|^2
   for complex parameter pairs (zero phase shear), plus standard AdamW for real
   parameters with strict zero weight decay on MZI angle parameters.
"""
from __future__ import annotations
from typing import Iterable, List, Optional, Sequence, Set, Tuple
from tinygrad import Tensor, dtypes
from mycelium.wave.complex_tensor import ComplexTensor


def complex_newton_schulz(
  g: ComplexTensor,
  steps: int = 5,
  mode: str = "quintic",
  eps: float = 1e-7,
) -> ComplexTensor:
  """Orthogonalize 2D complex matrix G using conjugate-transpose Newton-Schulz (G G^H).

  Args:
    g: 2D ComplexTensor of shape (m, n).
    steps: Number of NS iterations (default 5).
    mode: "quintic" (Muon coefficients, spectrum in [0.5, 1.5]) or
          "cubic" (1.5 X - 0.5 (X X^H) X, spectrum in [0.8, 1.2]).
  """
  if g.ndim != 2:
    raise ValueError(f"complex_newton_schulz expects 2D ComplexTensor, got shape {g.shape}")
  m, n = g.shape
  transposed = m > n
  x = g.H if transposed else g

  # Frobenius norm normalization so initial singular values <= 1
  frob = (x.abs2().sum() + eps * eps).sqrt()
  x = x / frob

  if mode == "quintic":
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
      a_mat = x @ x.H
      b_mat = a_mat * b + (a_mat @ a_mat) * c
      x = x * a + (b_mat @ x)
  elif mode == "cubic":
    for _ in range(steps):
      a_mat = x @ x.H
      x = x * 1.5 - (a_mat @ x) * 0.5
  else:
    raise ValueError(f"Unknown NS mode: {mode}")

  return x.H if transposed else x


class ComplexMuon:
  """Complex Muon optimizer using G G^H Newton-Schulz orthogonalization on 2D ComplexTensors."""

  def __init__(
    self,
    complex_params: Sequence[ComplexTensor],
    lr: float = 2e-2,
    momentum: float = 0.95,
    ns_steps: int = 5,
    ns_mode: str = "quintic",
    weight_decay: float = 0.0,
    nesterov: bool = True,
  ):
    self.params: List[ComplexTensor] = list(complex_params)
    for p in self.params:
      if p.ndim != 2:
        raise ValueError(f"ComplexMuon requires 2D ComplexTensor params, got {p.shape}")
    self.lr = lr
    self.momentum = momentum
    self.ns_steps = ns_steps
    self.ns_mode = ns_mode
    self.weight_decay = weight_decay
    self.nesterov = nesterov
    self.bufs: List[ComplexTensor] = [
      ComplexTensor.zeros(*p.shape, dtype=p.dtype) for p in self.params
    ]

  def zero_grad(self):
    for p in self.params:
      p.re.grad = None
      p.im.grad = None

  def step(self):
    to_realize: List[Tensor] = []
    for i, p in enumerate(self.params):
      if p.re.grad is None and p.im.grad is None:
        continue
      g_re = p.re.grad if p.re.grad is not None else Tensor.zeros_like(p.re)
      g_im = p.im.grad if p.im.grad is not None else Tensor.zeros_like(p.im)
      g = ComplexTensor(g_re.detach(), g_im.detach())

      buf = self.bufs[i] * self.momentum + g
      self.bufs[i] = ComplexTensor(buf.re.contiguous(), buf.im.contiguous())
      upd_in = (g + self.bufs[i] * self.momentum) if self.nesterov else self.bufs[i]

      orth = complex_newton_schulz(upd_in, steps=self.ns_steps, mode=self.ns_mode)
      # Aspect-ratio scaling matching standard Muon
      scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
      step_lr = self.lr * scale

      if self.weight_decay != 0.0:
        new_re = p.re.detach() * (1.0 - self.lr * self.weight_decay) - orth.re * step_lr
        new_im = p.im.detach() * (1.0 - self.lr * self.weight_decay) - orth.im * step_lr
      else:
        new_re = p.re.detach() - orth.re * step_lr
        new_im = p.im.detach() - orth.im * step_lr

      p.re.assign(new_re)
      p.im.assign(new_im)
      to_realize.extend([p.re, p.im, self.bufs[i].re, self.bufs[i].im])

    if to_realize:
      Tensor.realize(*to_realize)


class ComplexCoupledAdamW:
  """Complex-Coupled AdamW with shared variance v_t for complex pairs & zero-WD support.

  For each ComplexTensor parameter (re, im):
      m_t = beta1 * m_{t-1} + (1 - beta1) * g
      v_t = beta2 * v_{t-1} + (1 - beta2) * (g_re^2 + g_im^2)   [SHARED real variance]
      Delta w = -lr * m_hat / (sqrt(v_hat) + eps)
  Because `re` and `im` divide by the exact same scalar denom `sqrt(v_hat) + eps`,
  angle(Delta w) == angle(-m_t) with zero phase shearing (when weight_decay == 0).

  MZI angle parameters passed via `no_decay_params` are guaranteed weight_decay = 0.0.
  """

  def __init__(
    self,
    complex_params: Sequence[ComplexTensor] = (),
    real_params: Sequence[Tensor] = (),
    no_decay_params: Sequence[Tensor] = (),
    lr: float = 1e-3,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
  ):
    self.complex_params: List[ComplexTensor] = list(complex_params)
    self.no_decay_ids: Set[int] = {id(t) for t in no_decay_params}

    # Deduplicate real_params + no_decay_params preserving order
    seen: Set[int] = set()
    self.real_params: List[Tensor] = []
    for t in list(real_params) + list(no_decay_params):
      if id(t) not in seen:
        seen.add(id(t))
        self.real_params.append(t)

    self.lr = lr
    self.b1 = b1
    self.b2 = b2
    self.eps = eps
    self.weight_decay = weight_decay
    self.t = 0

    # Complex state: complex m, shared real v
    self.c_m: List[ComplexTensor] = [
      ComplexTensor.zeros(*p.shape, dtype=p.dtype) for p in self.complex_params
    ]
    self.c_v: List[Tensor] = [
      Tensor.zeros(*p.shape, dtype=p.dtype) for p in self.complex_params
    ]

    # Real state
    self.r_m: List[Tensor] = [Tensor.zeros(*p.shape, dtype=p.dtype) for p in self.real_params]
    self.r_v: List[Tensor] = [Tensor.zeros(*p.shape, dtype=p.dtype) for p in self.real_params]

  def zero_grad(self):
    for p in self.complex_params:
      p.re.grad = None
      p.im.grad = None
    for p in self.real_params:
      p.grad = None

  def step(self):
    self.t += 1
    bc1 = 1.0 - (self.b1 ** self.t)
    bc2 = 1.0 - (self.b2 ** self.t)
    to_realize: List[Tensor] = []

    # 1. Complex-coupled parameters
    for i, p in enumerate(self.complex_params):
      if p.re.grad is None and p.im.grad is None:
        continue
      g_re = p.re.grad.detach() if p.re.grad is not None else Tensor.zeros_like(p.re)
      g_im = p.im.grad.detach() if p.im.grad is not None else Tensor.zeros_like(p.im)

      m_re = self.c_m[i].re * self.b1 + g_re * (1.0 - self.b1)
      m_im = self.c_m[i].im * self.b1 + g_im * (1.0 - self.b1)
      # Shared variance from |g|^2 = g_re^2 + g_im^2
      g_abs2 = g_re * g_re + g_im * g_im
      v = self.c_v[i] * self.b2 + g_abs2 * (1.0 - self.b2)

      self.c_m[i] = ComplexTensor(m_re.contiguous(), m_im.contiguous())
      self.c_v[i] = v.contiguous()

      denom = (v / bc2).sqrt() + self.eps
      eff_scale = (self.lr / bc1) / denom
      wd = 0.0 if (id(p.re) in self.no_decay_ids or id(p.im) in self.no_decay_ids) else self.weight_decay

      if wd != 0.0:
        new_re = p.re.detach() * (1.0 - self.lr * wd) - m_re * eff_scale
        new_im = p.im.detach() * (1.0 - self.lr * wd) - m_im * eff_scale
      else:
        new_re = p.re.detach() - m_re * eff_scale
        new_im = p.im.detach() - m_im * eff_scale
      p.re.assign(new_re)
      p.im.assign(new_im)
      to_realize.extend([p.re, p.im, self.c_m[i].re, self.c_m[i].im, self.c_v[i]])

    # 2. Real parameters (MZI angles get strictly wd == 0.0)
    for i, p in enumerate(self.real_params):
      if p.grad is None:
        continue
      g = p.grad.detach()
      m = self.r_m[i] * self.b1 + g * (1.0 - self.b1)
      v = self.r_v[i] * self.b2 + (g * g) * (1.0 - self.b2)
      self.r_m[i] = m.contiguous()
      self.r_v[i] = v.contiguous()

      denom = (v / bc2).sqrt() + self.eps
      step_scale = self.lr / bc1
      wd = 0.0 if id(p) in self.no_decay_ids else self.weight_decay

      new_p = p.detach() * (1.0 - self.lr * wd) - step_scale * (m / denom)
      p.assign(new_p)
      to_realize.extend([p, self.r_m[i], self.r_v[i]])

    if to_realize:
      Tensor.realize(*to_realize)

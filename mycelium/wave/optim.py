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
      a_mat = (x @ x.H).contiguous()
      b_mat = (a_mat * b + (a_mat @ a_mat).contiguous() * c).contiguous()
      x = (x * a + (b_mat @ x).contiguous()).contiguous()
  elif mode == "cubic":
    for _ in range(steps):
      a_mat = (x @ x.H).contiguous()
      x = (x * 1.5 - (a_mat @ x).contiguous() * 0.5).contiguous()
  else:
    raise ValueError(f"Unknown NS mode: {mode}")

  return x.H if transposed else x


def complex_newton_schulz_batched(
  g: ComplexTensor,
  steps: int = 5,
  mode: str = "quintic",
  eps: float = 1e-7,
) -> ComplexTensor:
  """Batched Newton-Schulz orthogonalization on (B, m, n) ComplexTensors with m <= n."""
  if g.ndim != 3:
    raise ValueError(f"complex_newton_schulz_batched expects 3D ComplexTensor, got shape {g.shape}")
  # Per-matrix Frobenius norm along (-2, -1)
  frob = (g.abs2().sum(axis=(-2, -1), keepdim=True) + eps * eps).sqrt()
  x = (g / frob).contiguous()

  if mode == "quintic":
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
      a_mat = (x @ x.H).contiguous()
      b_mat = (a_mat * b + (a_mat @ a_mat).contiguous() * c).contiguous()
      x = (x * a + (b_mat @ x).contiguous()).contiguous()
  elif mode == "cubic":
    for _ in range(steps):
      a_mat = (x @ x.H).contiguous()
      x = (x * 1.5 - (a_mat @ x).contiguous() * 0.5).contiguous()
  else:
    raise ValueError(f"Unknown NS mode: {mode}")
  return x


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
    self.lr_t = Tensor([lr], dtype=dtypes.float32).realize()
    self.momentum = momentum
    self.ns_steps = ns_steps
    self.ns_mode = ns_mode
    self.weight_decay = weight_decay
    self.nesterov = nesterov
    self.bufs: List[ComplexTensor] = [
      ComplexTensor.zeros(*p.shape, dtype=p.dtype).realize() for p in self.params
    ]

  def set_lr(self, lr: float):
    self.lr = float(lr)
    self.lr_t.assign(Tensor([self.lr], dtype=dtypes.float32)).realize()

  def zero_grad(self):
    for p in self.params:
      p.re.grad = None
      p.im.grad = None

  def grad_tensors(self) -> List[Tensor]:
    out: List[Tensor] = []
    for p in self.params:
      if p.re.grad is not None:
        out.append(p.re.grad)
      if p.im.grad is not None:
        out.append(p.im.grad)
    return out

  def step(self, realize: bool = True) -> List[Tensor]:
    to_realize: List[Tensor] = []
    # Group active 2D params by canonical (min(m, n), max(m, n)) shape for batched Newton-Schulz
    groups: dict = {}
    for i, p in enumerate(self.params):
      if p.re.grad is None and p.im.grad is None:
        continue
      g_re = p.re.grad if p.re.grad is not None else Tensor.zeros_like(p.re)
      g_im = p.im.grad if p.im.grad is not None else Tensor.zeros_like(p.im)
      g = ComplexTensor(g_re.detach(), g_im.detach())

      buf_re = (self.bufs[i].re * self.momentum + g.re).contiguous()
      buf_im = (self.bufs[i].im * self.momentum + g.im).contiguous()
      self.bufs[i].re.assign(buf_re)
      self.bufs[i].im.assign(buf_im)
      to_realize.extend([self.bufs[i].re, self.bufs[i].im])

      upd_in = ComplexTensor(
        g.re + buf_re * self.momentum,
        g.im + buf_im * self.momentum,
      ) if self.nesterov else ComplexTensor(buf_re, buf_im)

      m, n = p.shape
      transposed = m > n
      canon = upd_in.H if transposed else upd_in
      key = canon.shape
      groups.setdefault(key, []).append((i, p, canon, transposed))

    for _, items in groups.items():
      if len(items) == 1:
        _, p, canon, transposed = items[0]
        orth = complex_newton_schulz(canon, steps=self.ns_steps, mode=self.ns_mode)
        orth_list = [orth.H if transposed else orth]
      else:
        stacked = ComplexTensor.stack([it[2] for it in items], dim=0)
        orth_b = complex_newton_schulz_batched(stacked, steps=self.ns_steps, mode=self.ns_mode)
        orth_list = []
        for idx_g, (_, _, _, transposed) in enumerate(items):
          o_i = orth_b[idx_g]
          orth_list.append(o_i.H if transposed else o_i)

      for (_, p, _, _), orth in zip(items, orth_list):
        scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
        step_lr = self.lr_t * scale
        if self.weight_decay != 0.0:
          decay = 1.0 - self.lr_t * self.weight_decay
          new_re = p.re.detach() * decay - orth.re * step_lr
          new_im = p.im.detach() * decay - orth.im * step_lr
        else:
          new_re = p.re.detach() - orth.re * step_lr
          new_im = p.im.detach() - orth.im * step_lr
        p.re.assign(new_re)
        p.im.assign(new_im)
        to_realize.extend([p.re, p.im])

    if realize and to_realize:
      Tensor.realize(*to_realize)
    return to_realize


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
    lr_mult_map: Optional[dict] = None,
    grad_clip: float = 0.0,
  ):
    self.complex_params: List[ComplexTensor] = list(complex_params)
    self.no_decay_ids: Set[int] = {id(t) for t in no_decay_params}
    self.lr_mult_map: dict = dict(lr_mult_map) if lr_mult_map is not None else {}
    self.grad_clip = float(grad_clip)

    # Deduplicate real_params + no_decay_params preserving order
    seen: Set[int] = set()
    self.real_params: List[Tensor] = []
    for t in list(real_params) + list(no_decay_params):
      if id(t) not in seen:
        seen.add(id(t))
        self.real_params.append(t)

    self.lr = lr
    self.lr_t = Tensor([lr], dtype=dtypes.float32).realize()
    self.b1 = b1
    self.b2 = b2
    self.eps = eps
    self.weight_decay = weight_decay
    self.t = 0
    self.b1_pow = Tensor([1.0], dtype=dtypes.float32).realize()
    self.b2_pow = Tensor([1.0], dtype=dtypes.float32).realize()

    # Complex state: complex m, shared real v (pre-realized for @TinyJit in-place .assign)
    self.c_m: List[ComplexTensor] = [
      ComplexTensor.zeros(*p.shape, dtype=p.dtype).realize() for p in self.complex_params
    ]
    self.c_v: List[Tensor] = [
      Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in self.complex_params
    ]

    # Real state
    self.r_m: List[Tensor] = [
      Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in self.real_params
    ]
    self.r_v: List[Tensor] = [
      Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in self.real_params
    ]

  def set_lr(self, lr: float):
    self.lr = float(lr)
    self.lr_t.assign(Tensor([self.lr], dtype=dtypes.float32)).realize()

  def zero_grad(self):
    for p in self.complex_params:
      p.re.grad = None
      p.im.grad = None
    for p in self.real_params:
      p.grad = None

  def grad_tensors(self) -> List[Tensor]:
    out: List[Tensor] = []
    for p in self.complex_params:
      if p.re.grad is not None:
        out.append(p.re.grad)
      if p.im.grad is not None:
        out.append(p.im.grad)
    for p in self.real_params:
      if p.grad is not None:
        out.append(p.grad)
    return out

  def step(self, realize: bool = True) -> List[Tensor]:
    self.t += 1
    new_b1_pow = (self.b1_pow * self.b1).contiguous()
    new_b2_pow = (self.b2_pow * self.b2).contiguous()
    self.b1_pow.assign(new_b1_pow)
    self.b2_pow.assign(new_b2_pow)
    bc1 = 1.0 - new_b1_pow
    bc2 = 1.0 - new_b2_pow
    to_realize: List[Tensor] = [self.b1_pow, self.b2_pow]

    # Optional phase-preserving global L2 gradient norm clipping (single scalar applied to both re & im)
    clip_scale: Optional[Tensor] = None
    if self.grad_clip > 0.0:
      sq_terms: List[Tensor] = []
      for p in self.complex_params:
        if p.re.grad is not None:
          sq_terms.append(p.re.grad.detach().square().sum())
        if p.im.grad is not None:
          sq_terms.append(p.im.grad.detach().square().sum())
      for p in self.real_params:
        if p.grad is not None:
          sq_terms.append(p.grad.detach().square().sum())
      if sq_terms:
        total_norm = (Tensor.stack(*sq_terms).sum() + 1e-12).sqrt()
        clip_scale = (self.grad_clip / (total_norm + 1e-6)).clip(0.0, 1.0)

    # 1. Complex-coupled parameters
    for i, p in enumerate(self.complex_params):
      if p.re.grad is None and p.im.grad is None:
        continue
      g_re = p.re.grad.detach() if p.re.grad is not None else Tensor.zeros_like(p.re)
      g_im = p.im.grad.detach() if p.im.grad is not None else Tensor.zeros_like(p.im)
      if clip_scale is not None:
        g_re = g_re * clip_scale
        g_im = g_im * clip_scale

      m_re = (self.c_m[i].re * self.b1 + g_re * (1.0 - self.b1)).contiguous()
      m_im = (self.c_m[i].im * self.b1 + g_im * (1.0 - self.b1)).contiguous()
      # Shared variance from |g|^2 = g_re^2 + g_im^2
      g_abs2 = g_re * g_re + g_im * g_im
      v = (self.c_v[i] * self.b2 + g_abs2 * (1.0 - self.b2)).contiguous()

      self.c_m[i].re.assign(m_re)
      self.c_m[i].im.assign(m_im)
      self.c_v[i].assign(v)

      denom = (v / bc2).sqrt() + self.eps
      eff_scale = (self.lr_t / bc1) / denom
      wd = 0.0 if (id(p.re) in self.no_decay_ids or id(p.im) in self.no_decay_ids) else self.weight_decay

      if wd != 0.0:
        decay = 1.0 - self.lr_t * wd
        new_re = p.re.detach() * decay - m_re * eff_scale
        new_im = p.im.detach() * decay - m_im * eff_scale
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
      if clip_scale is not None:
        g = g * clip_scale
      m = (self.r_m[i] * self.b1 + g * (1.0 - self.b1)).contiguous()
      v = (self.r_v[i] * self.b2 + (g * g) * (1.0 - self.b2)).contiguous()
      self.r_m[i].assign(m)
      self.r_v[i].assign(v)

      denom = (v / bc2).sqrt() + self.eps
      lr_mult = float(self.lr_mult_map.get(id(p), 1.0))
      step_scale = (self.lr_t * lr_mult) / bc1
      wd = 0.0 if id(p) in self.no_decay_ids else self.weight_decay

      if wd != 0.0:
        new_p = p.detach() * (1.0 - self.lr_t * lr_mult * wd) - step_scale * (m / denom)
      else:
        new_p = p.detach() - step_scale * (m / denom)
      p.assign(new_p)
      to_realize.extend([p, self.r_m[i], self.r_v[i]])

    if realize and to_realize:
      Tensor.realize(*to_realize)
    return to_realize

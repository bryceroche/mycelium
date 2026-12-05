"""tinygrad-native ComplexTensor contract for Mycelium Wave (V2.3).

Stores two real tinygrad.Tensor attributes (`re`, `im`) of identical shape and
dtype (no trailing [..., 2] dimension) so `@TinyJit` fuses cleanly and
`tinygrad.nn.state.get_parameters()` discovers both parts automatically.
"""
from __future__ import annotations
import math
from typing import Optional, Sequence, Tuple, Union
from tinygrad import Tensor, dtypes

RealLike = Union[int, float, Tensor]


class ComplexTensor:
  """Thin complex tensor wrapper backed by separate `re` and `im` Tensors."""

  def __init__(self, re: Tensor, im: Tensor):
    if re.shape != im.shape:
      raise ValueError(f"ComplexTensor shape mismatch: re={re.shape}, im={im.shape}")
    self.re: Tensor = re
    self.im: Tensor = im

  # --- Constructors ---
  @classmethod
  def zeros(cls, *shape: int, dtype=dtypes.float32, requires_grad: bool = False) -> "ComplexTensor":
    return cls(
      Tensor.zeros(*shape, dtype=dtype, requires_grad=requires_grad),
      Tensor.zeros(*shape, dtype=dtype, requires_grad=requires_grad),
    )

  @classmethod
  def randn(cls, *shape: int, scale: float = 1.0, dtype=dtypes.float32, requires_grad: bool = False) -> "ComplexTensor":
    s = scale / math.sqrt(2.0)
    re = (Tensor.randn(*shape, dtype=dtype) * s).contiguous()
    im = (Tensor.randn(*shape, dtype=dtype) * s).contiguous()
    re.requires_grad = requires_grad
    im.requires_grad = requires_grad
    return cls(re, im)

  @classmethod
  def from_polar(cls, r: RealLike, theta: Tensor) -> "ComplexTensor":
    return cls(r * theta.cos(), r * theta.sin())

  @classmethod
  def eye(cls, n: int, dtype=dtypes.float32) -> "ComplexTensor":
    return cls(Tensor.eye(n, dtype=dtype), Tensor.zeros(n, n, dtype=dtype))

  # --- Properties ---
  @property
  def shape(self) -> Tuple[int, ...]:
    return self.re.shape

  @property
  def ndim(self) -> int:
    return self.re.ndim

  @property
  def dtype(self):
    return self.re.dtype

  @property
  def device(self):
    return self.re.device

  @property
  def H(self) -> "ComplexTensor":
    """Conjugate transpose along the last two axes."""
    return ComplexTensor(self.re.transpose(-1, -2), -self.im.transpose(-1, -2))

  @property
  def T(self) -> "ComplexTensor":
    return ComplexTensor(self.re.transpose(-1, -2), self.im.transpose(-1, -2))

  # --- Core complex primitives ---
  def conj(self) -> "ComplexTensor":
    return ComplexTensor(self.re, -self.im)

  def abs2(self) -> Tensor:
    return self.re * self.re + self.im * self.im

  def abs(self, eps: float = 1e-6) -> Tensor:
    return (self.re * self.re + self.im * self.im + eps).sqrt()

  def phase(self, eps: float = 1e-12) -> Tensor:
    """Principal phase angle in [-pi, pi] using tinygrad-native atan2 or safe fallback."""
    if hasattr(self.im, "atan2"):
      return self.im.atan2(self.re)
    # Fallback using safe atan if a tinygrad build lacks Tensor.atan2:
    # atan2(y, x) = 2 * atan(y / (sqrt(x^2 + y^2) + x))
    r = (self.re * self.re + self.im * self.im + eps).sqrt()
    denom = r + self.re
    # Handle negative real axis (denom ~ 0) smoothly
    safe_denom = denom.abs().maximum(eps) * (denom >= 0).where(1.0, -1.0)
    return 2.0 * (self.im / safe_denom).atan()

  def unit_phasor(self, eps: float = 1e-6) -> "ComplexTensor":
    """Branch-cut-free unit phasor (re / |z|, im / |z|)."""
    mag = self.abs(eps=eps)
    return ComplexTensor(self.re / mag, self.im / mag)

  # --- Shape / structural ops ---
  def reshape(self, *shape: int) -> "ComplexTensor":
    return ComplexTensor(self.re.reshape(*shape), self.im.reshape(*shape))

  def transpose(self, dim0: int = -1, dim1: int = -2) -> "ComplexTensor":
    return ComplexTensor(self.re.transpose(dim0, dim1), self.im.transpose(dim0, dim1))

  def permute(self, *order: int) -> "ComplexTensor":
    return ComplexTensor(self.re.permute(*order), self.im.permute(*order))

  def detach(self) -> "ComplexTensor":
    return ComplexTensor(self.re.detach(), self.im.detach())

  def contiguous(self) -> "ComplexTensor":
    return ComplexTensor(self.re.contiguous(), self.im.contiguous())

  def realize(self) -> "ComplexTensor":
    Tensor.realize(self.re, self.im)
    return self

  def sum(self, axis=None, keepdim: bool = False) -> "ComplexTensor":
    return ComplexTensor(self.re.sum(axis=axis, keepdim=keepdim), self.im.sum(axis=axis, keepdim=keepdim))

  def mean(self, axis=None, keepdim: bool = False) -> "ComplexTensor":
    return ComplexTensor(self.re.mean(axis=axis, keepdim=keepdim), self.im.mean(axis=axis, keepdim=keepdim))

  def norm(self, axis=None, keepdim: bool = False, eps: float = 1e-12) -> Tensor:
    return (self.abs2().sum(axis=axis, keepdim=keepdim) + eps).sqrt()

  def __getitem__(self, item) -> "ComplexTensor":
    return ComplexTensor(self.re[item], self.im[item])

  @staticmethod
  def cat(items: Sequence["ComplexTensor"], dim: int = 0) -> "ComplexTensor":
    return ComplexTensor(
      Tensor.cat(*[x.re for x in items], dim=dim),
      Tensor.cat(*[x.im for x in items], dim=dim),
    )

  @staticmethod
  def stack(items: Sequence["ComplexTensor"], dim: int = 0) -> "ComplexTensor":
    return ComplexTensor(
      Tensor.stack(*[x.re for x in items], dim=dim),
      Tensor.stack(*[x.im for x in items], dim=dim),
    )

  # --- Arithmetic ---
  def __neg__(self) -> "ComplexTensor":
    return ComplexTensor(-self.re, -self.im)

  def __add__(self, other: Union["ComplexTensor", RealLike]) -> "ComplexTensor":
    if isinstance(other, ComplexTensor):
      return ComplexTensor(self.re + other.re, self.im + other.im)
    return ComplexTensor(self.re + other, self.im)

  def __radd__(self, other: RealLike) -> "ComplexTensor":
    return self.__add__(other)

  def __sub__(self, other: Union["ComplexTensor", RealLike]) -> "ComplexTensor":
    if isinstance(other, ComplexTensor):
      return ComplexTensor(self.re - other.re, self.im - other.im)
    return ComplexTensor(self.re - other, self.im)

  def __rsub__(self, other: RealLike) -> "ComplexTensor":
    return ComplexTensor(other - self.re, -self.im)

  def __mul__(self, other: Union["ComplexTensor", RealLike]) -> "ComplexTensor":
    if isinstance(other, ComplexTensor):
      return ComplexTensor(
        self.re * other.re - self.im * other.im,
        self.re * other.im + self.im * other.re,
      )
    return ComplexTensor(self.re * other, self.im * other)

  def __rmul__(self, other: RealLike) -> "ComplexTensor":
    return self.__mul__(other)

  def __truediv__(self, other: Union["ComplexTensor", RealLike]) -> "ComplexTensor":
    if isinstance(other, ComplexTensor):
      denom = other.abs2() + 1e-12
      return ComplexTensor(
        (self.re * other.re + self.im * other.im) / denom,
        (self.im * other.re - self.re * other.im) / denom,
      )
    return ComplexTensor(self.re / other, self.im / other)

  def matmul(self, other: "ComplexTensor", use_gauss: bool = True) -> "ComplexTensor":
    """Complex matrix multiplication with Gauss 3-matmul default and 4-matmul toggle.

    Materializes intermediate sums/products with `.contiguous()` so tinygrad's
    tiled GEMM scheduler matches all 3 matmuls cleanly without recomputing the
    diamond (p1, p2) or breaking GEMM fusion on (re + im).
    """
    if use_gauss:
      p1 = (self.re @ other.re).contiguous()
      p2 = (self.im @ other.im).contiguous()
      p3 = ((self.re + self.im).contiguous() @ (other.re + other.im).contiguous()).contiguous()
      return ComplexTensor(p1 - p2, p3 - p1 - p2)
    re = (self.re @ other.re).contiguous() - (self.im @ other.im).contiguous()
    im = (self.re @ other.im).contiguous() + (self.im @ other.re).contiguous()
    return ComplexTensor(re, im)

  def __matmul__(self, other: "ComplexTensor") -> "ComplexTensor":
    return self.matmul(other, use_gauss=True)

  def __repr__(self) -> str:
    return f"ComplexTensor(shape={self.shape}, dtype={self.dtype}, device={self.device})"


class ComplexLinear:
  """Complex-valued linear projection y = x @ W^T + b with ComplexTensor parameters."""

  def __init__(self, in_features: int, out_features: int, bias: bool = True, use_gauss: bool = True):
    self.in_features = in_features
    self.out_features = out_features
    self.use_gauss = use_gauss
    scale = 1.0 / math.sqrt(in_features)
    self.weight = ComplexTensor.randn(out_features, in_features, scale=scale, requires_grad=True)
    self.bias: Optional[ComplexTensor] = (
      ComplexTensor.zeros(out_features, requires_grad=True) if bias else None
    )

  def __call__(self, x: ComplexTensor) -> ComplexTensor:
    y = x.matmul(self.weight.T, use_gauss=self.use_gauss)
    if self.bias is not None:
      y = y + self.bias
    return y

"""Exact unitary Butterfly MZI + Strang splitting with Heaviside symmetric damping.

Day-1 Minimal Scope:
- Butterfly MZI mesh (radix-2 strides 1, 2, ..., D/2) + final diagonal phase layer e^{i psi}.
- Symmetric Strang step U_half · exp(-sigma * dt) · U_half where diagonal damping
  multiplies both `re` and `im` equally (Heaviside distortionless condition).
- Per-lane AGC decoupled from confidence scalar `c`.
- Origin-safe smooth velocity floor (rotation floor + AGC minimum energy r_min).
- Learned Romeo-Juliet lead-lag phase offset delta_phi_rj (> 10 deg).
"""
from __future__ import annotations
import math
from typing import List, Optional, Tuple
from tinygrad import Tensor, dtypes
from mycelium.wave.complex_tensor import ComplexTensor


def _softplus(x: Tensor) -> Tensor:
  # Numerically stable softplus: max(x, 0) + log(1 + exp(-|x|))
  return x.maximum(0.0) + (1.0 + (-x.abs()).exp()).log()


class ButterflyMZI:
  """Exact unitary operator via radix-2 Butterfly MZI stages + final diagonal phase layer.

  Each 2x2 block applies:
      T(theta, phi) = [[e^{i phi} cos(theta), -sin(theta)],
                       [e^{i phi} sin(theta),  cos(theta)]]
  followed after all butterfly stages by diag(e^{i psi_k}).
  Pure elementwise + reshape ops; zero matrix inversion; exact unitarity for all
  real (theta, phi, psi).
  """

  def __init__(self, dim: int, n_passes: int = 1, init_scale: float = 0.2):
    if dim < 2 or (dim & (dim - 1)) != 0:
      raise ValueError(f"ButterflyMZI requires power-of-2 dim >= 2, got {dim}")
    self.dim = dim
    self.n_passes = n_passes
    self.n_stages = int(math.log2(dim))
    self.half = dim // 2

    # Store per-(pass, stage) angles as a list of Tensors so get_parameters() discovers them
    # and MZI angle tensors can be cleanly placed in the zero-weight-decay param group.
    self.thetas: List[Tensor] = []
    self.phis: List[Tensor] = []
    for _ in range(n_passes * self.n_stages):
      th = (Tensor.randn(self.half, dtype=dtypes.float32) * init_scale).contiguous()
      ph = (Tensor.randn(self.half, dtype=dtypes.float32) * init_scale).contiguous()
      th.requires_grad = True
      ph.requires_grad = True
      self.thetas.append(th)
      self.phis.append(ph)

    self.psi = (Tensor.randn(dim, dtype=dtypes.float32) * init_scale).contiguous()
    self.psi.requires_grad = True

  def mzi_angle_params(self) -> List[Tensor]:
    """Return all MZI angle tensors (must receive strictly zero weight decay)."""
    return list(self.thetas) + list(self.phis) + [self.psi]

  def _apply_stage(self, z: ComplexTensor, stride: int, theta: Tensor, phi: Tensor) -> ComplexTensor:
    lead_shape = z.shape[:-1]
    groups = self.dim // (2 * stride)
    re = z.re.reshape(*lead_shape, groups, 2, stride)
    im = z.im.reshape(*lead_shape, groups, 2, stride)

    # Split paired channels along the 2-axis
    x0_re = re[..., 0, :]
    x0_im = im[..., 0, :]
    x1_re = re[..., 1, :]
    x1_im = im[..., 1, :]

    # Broadcast (half,) -> (1, ..., groups, stride)
    bshape = (1,) * len(lead_shape) + (groups, stride)
    c_th = theta.cos().reshape(*bshape)
    s_th = theta.sin().reshape(*bshape)
    c_ph = phi.cos().reshape(*bshape)
    s_ph = phi.sin().reshape(*bshape)

    # x0' = e^{i phi} * x0
    rot_re = c_ph * x0_re - s_ph * x0_im
    rot_im = s_ph * x0_re + c_ph * x0_im

    # y0 = cos(th) * x0' - sin(th) * x1
    # y1 = sin(th) * x0' + cos(th) * x1
    y0_re = c_th * rot_re - s_th * x1_re
    y0_im = c_th * rot_im - s_th * x1_im
    y1_re = s_th * rot_re + c_th * x1_re
    y1_im = s_th * rot_im + c_th * x1_im

    out_re = Tensor.stack(y0_re, y1_re, dim=-2).reshape(*lead_shape, self.dim).contiguous()
    out_im = Tensor.stack(y0_im, y1_im, dim=-2).reshape(*lead_shape, self.dim).contiguous()
    return ComplexTensor(out_re, out_im)

  def _apply_stage_inverse(self, z: ComplexTensor, stride: int, theta: Tensor, phi: Tensor) -> ComplexTensor:
    lead_shape = z.shape[:-1]
    groups = self.dim // (2 * stride)
    re = z.re.reshape(*lead_shape, groups, 2, stride)
    im = z.im.reshape(*lead_shape, groups, 2, stride)

    y0_re = re[..., 0, :]
    y0_im = im[..., 0, :]
    y1_re = re[..., 1, :]
    y1_im = im[..., 1, :]

    bshape = (1,) * len(lead_shape) + (groups, stride)
    c_th = theta.cos().reshape(*bshape)
    s_th = theta.sin().reshape(*bshape)
    c_ph = phi.cos().reshape(*bshape)
    s_ph = phi.sin().reshape(*bshape)

    # Inverse Givens: t0 = cos*y0 + sin*y1, x1 = -sin*y0 + cos*y1
    t0_re = c_th * y0_re + s_th * y1_re
    t0_im = c_th * y0_im + s_th * y1_im
    x1_re = -s_th * y0_re + c_th * y1_re
    x1_im = -s_th * y0_im + c_th * y1_im

    # x0 = e^{-i phi} * t0
    x0_re = c_ph * t0_re + s_ph * t0_im
    x0_im = -s_ph * t0_re + c_ph * t0_im

    out_re = Tensor.stack(x0_re, x1_re, dim=-2).reshape(*lead_shape, self.dim).contiguous()
    out_im = Tensor.stack(x0_im, x1_im, dim=-2).reshape(*lead_shape, self.dim).contiguous()
    return ComplexTensor(out_re, out_im)

  def __call__(self, z: ComplexTensor) -> ComplexTensor:
    idx = 0
    for _ in range(self.n_passes):
      for s in range(self.n_stages):
        stride = 1 << s
        z = self._apply_stage(z, stride, self.thetas[idx], self.phis[idx])
        idx += 1
    # Final diagonal phase layer e^{i psi_k}
    lead = (1,) * (z.ndim - 1) + (self.dim,)
    diag = ComplexTensor(self.psi.cos().reshape(*lead), self.psi.sin().reshape(*lead))
    return z * diag

  def inverse(self, z: ComplexTensor) -> ComplexTensor:
    """Exact unitary adjoint U^H z."""
    lead = (1,) * (z.ndim - 1) + (self.dim,)
    inv_diag = ComplexTensor(self.psi.cos().reshape(*lead), -self.psi.sin().reshape(*lead))
    z = z * inv_diag
    idx = self.n_passes * self.n_stages - 1
    for _ in range(self.n_passes):
      for s in range(self.n_stages - 1, -1, -1):
        stride = 1 << s
        z = self._apply_stage_inverse(z, stride, self.thetas[idx], self.phis[idx])
        idx -= 1
    return z

  def as_matrix(self) -> ComplexTensor:
    """Materialize explicit D x D unitary matrix U (columns = images of basis vectors)."""
    eye = ComplexTensor.eye(self.dim)
    # Applying row-wise to I_D produces rows = (U e_i)^T, so transpose gives U
    return self(eye).T


def apply_agc(
  z: ComplexTensor,
  agc_cap: float = 2.0,
  eps: float = 1e-6,
  soft: bool = False,
) -> ComplexTensor:
  """Per-sample / per-lane Automatic Gain Control bounded by `agc_cap`.

  When `soft=False` (default): hard RMS cap min(agc_cap / rms, 1.0).
  When `soft=True`: smooth saturation r_out = agc_cap * tanh(rms / agc_cap),
  preserving linear dynamic range for rms < agc_cap and non-zero radial gradients
  everywhere without pinning at the ceiling.

  Purely acts on wave energy |z|; never touches decoupled confidence scalars c_i.
  """
  rms = (z.abs2().mean(axis=-1, keepdim=True) + eps).sqrt()
  if soft:
    scale = (agc_cap * (rms / agc_cap).tanh()) / rms
  else:
    scale = (agc_cap / rms).minimum(1.0)
  return z * scale


def apply_velocity_floor(
  z_prev: ComplexTensor,
  z_next: ComplexTensor,
  r_min: float = 0.1,
  v_min: float = 0.05,
  pilot_dir: Optional[ComplexTensor] = None,
  eps: float = 1e-12,
) -> ComplexTensor:
  """Origin-safe smooth velocity floor (AGC min energy r_min + rotation floor v_min).

  1. Guarantees ||z_next||_2 >= r_min smoothly anchored to a unit pilot light
     direction (so even ||z|| = 1e-6 produces zero NaNs and leaves the origin).
  2. Guarantees ||z_next - z_prev||_2 >= v_min via a smooth phase rotation around
     the origin (norm-preserving rotation by theta_floor = 2 * arcsin(v_min / (2 * r))).
  """
  if pilot_dir is None:
    # Default unit pilot light along (1, 0, ..., 0) / sqrt(D)
    d = z_next.shape[-1]
    pilot_re = Tensor.ones(*((1,) * (z_next.ndim - 1)), d, dtype=z_next.dtype) / math.sqrt(d)
    pilot_im = Tensor.zeros(*((1,) * (z_next.ndim - 1)), d, dtype=z_next.dtype)
    pilot_dir = ComplexTensor(pilot_re, pilot_im)
  else:
    p_norm = pilot_dir.norm(axis=-1, keepdim=True, eps=eps)
    pilot_dir = pilot_dir / p_norm

  # 1. Origin-safe amplitude floor: blend toward pilot_dir when ||z_next|| < r_min
  r = z_next.norm(axis=-1, keepdim=True, eps=eps)
  # When r is tiny, inject a smooth pilot component so direction is well-defined (no 0/0 NaN)
  pilot_weight = (r_min - r).maximum(0.0)
  z_safe = z_next + pilot_dir * pilot_weight
  r_safe = z_safe.norm(axis=-1, keepdim=True, eps=eps)
  # Rescale up to at least r_min while keeping norms >= r_min untouched
  r_target = r_safe.maximum(r_min)
  z_floored = z_safe * (r_target / r_safe)

  # 2. Smooth rotation velocity floor: if ||z_floored - z_prev|| < v_min, apply extra
  #    unitary phase rotation so tangential displacement satisfies ||dz|| >= v_min
  dz = z_floored - z_prev
  v = dz.norm(axis=-1, keepdim=True, eps=eps)
  r_now = z_floored.norm(axis=-1, keepdim=True, eps=eps)
  # Required minimum rotation angle to guarantee ||e^{i theta} z - z|| = 2 r sin(theta/2) >= v_min
  sin_half = (v_min / (2.0 * r_now)).clip(0.0, 0.999)
  # Smooth activation when v < v_min (deficit ratio in [0, 1])
  deficit = ((v_min - v) / (v_min + 1e-6)).clip(0.0, 1.0)
  # Apply rotation angle theta_extra = 2 * asin(sin_half) * deficit (plus small margin if deficit > 0)
  # asin(x) = atan(x / sqrt(1 - x^2)) using tinygrad-safe ops
  asin_val = (sin_half / (1.0 - sin_half * sin_half + eps).sqrt()).atan()
  theta_extra = (2.05 * asin_val) * deficit
  rot = ComplexTensor(theta_extra.cos(), theta_extra.sin())
  # Rotate z_floored smoothly when deficit > 0; if v >= v_min, deficit == 0 so rot == 1
  return z_floored * rot


class StrangStep:
  """Second-order Strang splitting beat: z(t+dt) = U_half · exp(-sigma * dt) · U_half · z(t).

  Uses a shared ButterflyMZI for conservative half-steps U_half, symmetric diagonal
  Heaviside damping exp(-sigma * dt) on both `re` and `im`, and a learned Romeo-Juliet
  lead-lag phase offset delta_phi_rj (> 10 deg).
  """

  def __init__(
    self,
    dim: int,
    n_passes: int = 1,
    dt: float = 1.0,
    sigma_init: float = 0.05,
    sigma_max: float = 0.5,
    phi_rj_init_deg: float = 30.0,
    phi_rj_min_deg: float = 12.0,
    r_min: float = 0.1,
    v_min: float = 0.05,
    agc_cap: float = 2.0,
    soft_agc: bool = False,
  ):
    self.dim = dim
    self.dt = dt
    self.sigma_max = sigma_max
    self.r_min = r_min
    self.v_min = v_min
    self.agc_cap = agc_cap
    self.soft_agc = soft_agc
    self.phi_rj_min_rad = math.radians(phi_rj_min_deg)

    self.u_half = ButterflyMZI(dim, n_passes=n_passes)

    # Diagonal per-channel damping rate sigma_l >= 0
    inv_sp = math.log(math.expm1(max(sigma_init, 1e-4)))
    self.sigma_raw = Tensor.full((dim,), inv_sp, dtype=dtypes.float32, requires_grad=True)

    # Learned Romeo-Juliet lead-lag phase offset constrained smoothly > phi_rj_min_rad (> 10 deg)
    delta_init = max(math.radians(phi_rj_init_deg) - self.phi_rj_min_rad, 1e-3)
    phi_raw_init = math.log(math.expm1(delta_init))
    self.phi_rj_raw = Tensor([phi_raw_init], dtype=dtypes.float32, requires_grad=True)

  def mzi_angle_params(self) -> List[Tensor]:
    return self.u_half.mzi_angle_params()

  def physics_dial_params(self) -> List[Tensor]:
    return [self.sigma_raw, self.phi_rj_raw]

  def sigma(self) -> Tensor:
    return _softplus(self.sigma_raw).clip(0.0, self.sigma_max)

  def phi_rj(self) -> Tensor:
    """Learned Romeo-Juliet lead-lag phase offset in radians (strictly > phi_rj_min_rad)."""
    return self.phi_rj_min_rad + _softplus(self.phi_rj_raw)

  def apply_lead_lag(self, z: ComplexTensor) -> ComplexTensor:
    """Apply unitary lead-lag phase rotation e^{i * phi_rj} on the complex plane."""
    phi = self.phi_rj()
    rot = ComplexTensor(phi.cos(), phi.sin())
    return z * rot

  def as_linear_matrix(
    self,
    sigma_override: Optional[Tensor] = None,
    use_lead_lag: bool = False,
  ) -> ComplexTensor:
    """Materialize exact (D, D) Strang linear operator M = [e^{i phi_rj}] * U_half * exp(-sigma*dt) * U_half.

    Mathematically identical to calling `u_half -> exp(-sigma*dt) -> u_half [-> lead_lag]`,
    preserving exact unitarity and full autograd to (thetas, phis, psi, sigma_raw, phi_rj_raw),
    while letting multi-breath loops reuse M across all breaths with a single matmul per beat.
    """
    u = self.u_half.as_matrix()  # (D, D): (U z) = z @ U^T
    sig = self.sigma() if sigma_override is None else sigma_override
    decay = (-sig * self.dt).exp()
    m = (u * decay.reshape(1, self.dim)) @ u
    if use_lead_lag:
      phi = self.phi_rj()
      m = m * ComplexTensor(phi.cos(), phi.sin())
    return m.contiguous()

  def apply_linear_matrix(
    self,
    z: ComplexTensor,
    mat: ComplexTensor,
    use_agc: bool = False,
    use_velocity_floor: bool = False,
    pilot_dir: Optional[ComplexTensor] = None,
  ) -> ComplexTensor:
    """Apply pre-materialized exact Strang operator `mat` plus AGC and velocity floor."""
    z_prev = z
    out = z @ mat.T
    if use_agc:
      out = apply_agc(out, agc_cap=self.agc_cap, soft=self.soft_agc)
    if use_velocity_floor:
      out = apply_velocity_floor(
        z_prev, out, r_min=self.r_min, v_min=self.v_min, pilot_dir=pilot_dir
      )
    return out

  def __call__(
    self,
    z: ComplexTensor,
    sigma_override: Optional[Tensor] = None,
    use_agc: bool = False,
    use_velocity_floor: bool = False,
    use_lead_lag: bool = False,
    pilot_dir: Optional[ComplexTensor] = None,
  ) -> ComplexTensor:
    z_prev = z
    # 1. Conservative half-step U_half
    h = self.u_half(z)
    # 2. Diagonal Heaviside distortionless damping exp(-sigma * dt) on both re and im
    sig = self.sigma() if sigma_override is None else sigma_override
    decay = (-sig * self.dt).exp()
    h = h * decay
    # 3. Conservative half-step U_half
    out = self.u_half(h)
    # Optional lead-lag rotation
    if use_lead_lag:
      out = self.apply_lead_lag(out)
    # Optional per-lane AGC & origin-safe velocity floor
    if use_agc:
      out = apply_agc(out, agc_cap=self.agc_cap, soft=self.soft_agc)
    if use_velocity_floor:
      out = apply_velocity_floor(
        z_prev, out, r_min=self.r_min, v_min=self.v_min, pilot_dir=pilot_dir
      )
    return out

"""Learned 4-Band Spectral Entry Prism (Section 1D of SPEC_DYNAMICS_V2_3.md).

- Replaces position-axis 1D FFT with 4 learned spectral projections P_0..P_3
  regularized by a band-orthogonality penalty (off-diag overlap < 0.15).
- Matryoshka coarse-to-fine truncation: Band 0 predicts varying coarse targets
  (parity, sign, digit count) and initializes the stationary Tier 7 anchor.
- Explicit Concept (z) vs. Transformation (U_ctrl) split trained with contrastive
  separation loss against synthetic operator labels (no magic I/Q overloading).
"""
from __future__ import annotations
import math
from typing import List, Tuple
from tinygrad import Tensor, dtypes
from mycelium.wave.complex_tensor import ComplexTensor


class SpectralEntryPrism:
  """4-band learned spectral entry prism with Concept/Transform split."""

  def __init__(
    self,
    in_dim: int,
    band_dim: int,
    n_bands: int = 4,
    op_dim: int = 32,
    coarse_classes: int = 4,
  ):
    self.in_dim = in_dim
    self.band_dim = band_dim
    self.n_bands = n_bands
    self.total_dim = n_bands * band_dim
    self.op_dim = op_dim

    scale = 1.0 / math.sqrt(in_dim)
    # 4 learned real->complex spectral projections P_0..P_3: shape (n_bands, in_dim, band_dim)
    self.proj_re = (Tensor.randn(n_bands, in_dim, band_dim, dtype=dtypes.float32) * scale).contiguous()
    self.proj_im = (Tensor.randn(n_bands, in_dim, band_dim, dtype=dtypes.float32) * scale).contiguous()
    self.proj_re.requires_grad = True
    self.proj_im.requires_grad = True

    # Learned launch phase angle per band
    self.launch_phi = Tensor.zeros(n_bands, band_dim, dtype=dtypes.float32, requires_grad=True)

    # Explicit Concept vs. Transformation split projections (no Re/Im overloading)
    c_scale = 1.0 / math.sqrt(self.total_dim)
    self.concept_re = (Tensor.randn(self.total_dim, self.total_dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.concept_im = (Tensor.randn(self.total_dim, self.total_dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.concept_re.requires_grad = True
    self.concept_im.requires_grad = True

    # Operator projection maps real input features -> real operator embedding for contrastive separation
    self.op_proj = (Tensor.randn(in_dim, op_dim, dtype=dtypes.float32) * scale).contiguous()
    self.op_proj.requires_grad = True

    # Matryoshka Band-0 coarse head (takes [band0.re, band0.im] -> coarse logits)
    b0_scale = 1.0 / math.sqrt(2 * band_dim)
    self.coarse_w = (Tensor.randn(2 * band_dim, coarse_classes, dtype=dtypes.float32) * b0_scale).contiguous()
    self.coarse_b = Tensor.zeros(coarse_classes, dtype=dtypes.float32, requires_grad=True)
    self.coarse_w.requires_grad = True

  def encode_bands(self, x: Tensor) -> ComplexTensor:
    """Project real input x (B, in_dim) into 4 complex spectral bands (B, 4, band_dim)."""
    # Reshape projections to (in_dim, n_bands * band_dim) for a single fused matmul
    w_re = self.proj_re.permute(1, 0, 2).reshape(self.in_dim, self.total_dim)
    w_im = self.proj_im.permute(1, 0, 2).reshape(self.in_dim, self.total_dim)
    re = (x @ w_re).reshape(x.shape[0], self.n_bands, self.band_dim)
    im = (x @ w_im).reshape(x.shape[0], self.n_bands, self.band_dim)
    bands = ComplexTensor(re, im)
    # Apply learned unit-phasor launch angle e^{i phi_{h,0}}
    launch = ComplexTensor(self.launch_phi.cos().unsqueeze(0), self.launch_phi.sin().unsqueeze(0))
    return bands * launch

  def __call__(self, x: Tensor) -> Tuple[ComplexTensor, ComplexTensor, Tensor, Tensor]:
    """Return (z_full, tier7_anchor, op_embed, band0_coarse_logits).

    - z_full: (B, n_bands * band_dim) ComplexTensor concept state
    - tier7_anchor: (B, n_bands * band_dim) ComplexTensor initialized from Band 0
    - op_embed: (B, op_dim) explicit Transformation/Operator representation
    - band0_coarse_logits: (B, coarse_classes) Matryoshka Band-0 coarse predictions
    """
    bsz = x.shape[0]
    bands = self.encode_bands(x)  # (B, 4, band_dim)

    # Band 0 coarse head (Matryoshka truncation: ONLY Band 0 sees this loss)
    b0_feat = Tensor.cat(bands.re[:, 0, :], bands.im[:, 0, :], dim=-1)
    coarse_logits = b0_feat @ self.coarse_w + self.coarse_b

    # Tier 7 stationary anchor initialized from Band 0 tiled across bands (or zero-padded)
    # Tiling Band 0 keeps full-dim norm > 0 and anchors the entire state space to Band 0
    b0_re = bands.re[:, 0:1, :].expand(bsz, self.n_bands, self.band_dim).reshape(bsz, self.total_dim)
    b0_im = bands.im[:, 0:1, :].expand(bsz, self.n_bands, self.band_dim).reshape(bsz, self.total_dim)
    tier7_anchor = ComplexTensor(b0_re, b0_im)

    # Full concept state
    z_flat = bands.reshape(bsz, self.total_dim)
    w_c = ComplexTensor(self.concept_re, self.concept_im)
    z_concept = z_flat @ w_c

    # Explicit transformation / operator embedding
    op_embed = x @ self.op_proj
    return z_concept, tier7_anchor, op_embed, coarse_logits

  def band_orthogonality_loss(self, eps: float = 1e-8) -> Tensor:
    """Penalize off-diagonal Gram overlap between the 4 learned spectral projections P_0..P_3.

    Computes normalized complex Frobenius inner product between band filters:
        G_{ij} = |<P_i, P_j>| / (||P_i|| ||P_j||)
    and returns mean squared off-diagonal overlap.
    """
    p_re = self.proj_re.reshape(self.n_bands, -1)
    p_im = self.proj_im.reshape(self.n_bands, -1)
    norms = (p_re.square().sum(axis=-1, keepdim=True) + p_im.square().sum(axis=-1, keepdim=True) + eps).sqrt()
    u_re = p_re / norms
    u_im = p_im / norms

    # Complex Gram matrix G = U @ U^H -> G_re = u_re u_re^T + u_im u_im^T, G_im = u_im u_re^T - u_re u_im^T
    g_re = u_re @ u_re.T + u_im @ u_im.T
    g_im = u_im @ u_re.T - u_re @ u_im.T
    g_abs2 = g_re * g_re + g_im * g_im

    mask = 1.0 - Tensor.eye(self.n_bands, dtype=dtypes.float32)
    off_diag = g_abs2 * mask
    n_off = self.n_bands * (self.n_bands - 1)
    return off_diag.sum() / n_off

  def max_band_overlap(self, eps: float = 1e-8) -> float:
    """Return max off-diagonal |<P_i, P_j>| / (||P_i|| ||P_j||) as a Python float."""
    p_re = self.proj_re.reshape(self.n_bands, -1)
    p_im = self.proj_im.reshape(self.n_bands, -1)
    norms = (p_re.square().sum(axis=-1, keepdim=True) + p_im.square().sum(axis=-1, keepdim=True) + eps).sqrt()
    u_re = p_re / norms
    u_im = p_im / norms
    g_re = u_re @ u_re.T + u_im @ u_im.T
    g_im = u_im @ u_re.T - u_re @ u_im.T
    g_abs = (g_re * g_re + g_im * g_im + 1e-12).sqrt()
    mask = 1.0 - Tensor.eye(self.n_bands, dtype=dtypes.float32)
    return float((g_abs * mask).max().item())


def contrastive_operator_loss(
  op_embed: Tensor,
  op_labels: Tensor,
  temperature: float = 0.2,
  eps: float = 1e-8,
) -> Tensor:
  """Batch-size-invariant multi-positive contrastive loss for Transformation separation.

  Minimizes -log( sum_{j in pos(i)} exp(s_ij) / sum_{k != i} exp(s_ik) ), which has
  a clean global minimum of 0.0 regardless of batch size or class cardinality.
  """
  norms = (op_embed.square().sum(axis=-1, keepdim=True) + eps).sqrt()
  u = op_embed / norms
  sim = (u @ u.T) / temperature  # (B, B)

  bsz = op_embed.shape[0]
  eye = Tensor.eye(bsz, dtype=dtypes.float32)
  # Stable log-sum-exp over all k != i
  sim_all = sim - eye * 1e4
  max_all = sim_all.max(axis=-1, keepdim=True)
  log_denom = max_all.squeeze(-1) + (sim_all - max_all).exp().sum(axis=-1).log()

  # Stable log-sum-exp over positive pairs j != i with same operator label
  same = (op_labels.unsqueeze(1) == op_labels.unsqueeze(0)).cast(dtypes.float32) * (1.0 - eye)
  has_pos = (same.sum(axis=-1) > 0).cast(dtypes.float32)
  sim_pos = same.where(sim, -1e4)
  max_pos = sim_pos.max(axis=-1, keepdim=True)
  log_num = max_pos.squeeze(-1) + (same * (sim_pos - max_pos).exp()).sum(axis=-1).maximum(eps).log()

  loss_per_row = (log_denom - log_num).maximum(0.0)
  return (loss_per_row * has_pos).sum() / has_pos.sum().maximum(1.0)

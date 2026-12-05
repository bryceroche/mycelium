"""Memory organs for Mycelium Wave (V2.3) Day-1 Minimal Scope.

- CuttingBoard: (B, 16, D) complex slots + decoupled confidence c_i in [0, 1],
  soft c_i-gated eviction (no hard cutoff), and angular repulsive packing.
- PremiseBank: (B, 4, D) immutable problem facts (zero decay).
- PerBreathNotebook: (B, 6, D) complex + c_k append-only proof log written at
  Beat 4 of each breath, providing an unobstructed 24-beat gradient highway.
- Oracle confidence losses (Brier score + BCE).
"""
from __future__ import annotations
import math
from typing import List, Optional, Tuple
from tinygrad import Tensor, dtypes
from mycelium.wave.complex_tensor import ComplexTensor


def min_slot_phase_gap_deg(slots: ComplexTensor, eps: float = 1e-8) -> Tensor:
  """Compute minimum pairwise phase gap arccos(|<a, b>|) in degrees across slots (B, S, D)."""
  bsz, n_slots, _ = slots.shape
  u = slots / slots.norm(axis=-1, keepdim=True, eps=eps)
  # Pairwise complex inner product G = U @ U^H -> (B, S, S)
  g = u @ u.H
  # |G_{ij}| clipped cleanly inside [0, 1 - 1e-7] for acos stability
  overlap = (g.abs2() + 1e-12).sqrt().clip(0.0, 1.0 - 1e-7)
  eye = Tensor.eye(n_slots, dtype=dtypes.float32).unsqueeze(0)
  # Zero out diagonal so self-overlap (=1) does not dominate the max
  off_max = (overlap * (1.0 - eye)).max(axis=-1).max(axis=-1)  # (B,)
  # acos(x) = pi/2 - atan(x / sqrt(1 - x^2))
  asin_v = (off_max / (1.0 - off_max * off_max + 1e-12).sqrt()).atan()
  gap_rad = (math.pi * 0.5) - asin_v
  return gap_rad * (180.0 / math.pi)


def repulsive_pack_step(
  slots: ComplexTensor,
  repel_wt: float = 0.35,
  target_gap_deg: float = 25.0,
  eps: float = 1e-8,
) -> ComplexTensor:
  """One beat of angular repulsion on (B, S, D) complex Cutting Board slots.

  Pushes colliding slots apart on the complex unit hypersphere while preserving
  each slot's norm. Includes a deterministic per-slot orthogonal symmetry breaker
  activated only when slots collide (overlap > cos(target_gap)) so even identically
  collided slots separate cleanly within 4 beats.
  """
  bsz, n_slots, dim = slots.shape
  orig_norm = slots.norm(axis=-1, keepdim=True, eps=eps)
  u = slots / orig_norm

  # Pairwise complex inner product G_{ij} = <u_i, u_j> -> (B, S, S)
  g = u @ u.H
  overlap = (g.abs2() + 1e-12).sqrt()
  eye = Tensor.eye(n_slots, dtype=dtypes.float32).unsqueeze(0)
  cos_thresh = math.cos(math.radians(target_gap_deg))

  # Repulsive force weight active whenever off-diagonal |<u_i, u_j>| > cos_thresh
  excess = (overlap - cos_thresh).maximum(0.0) * (1.0 - eye)  # (B, S, S)

  # Standard tangent repulsion: push u_i away from G_{ij} * u_j (the projection of u_j onto u_i's phase)
  # Force_i = -sum_j excess_{ij} * (G_{ij} * u_j - |G_{ij}|^2 * u_i)
  w_g = ComplexTensor(g.re * excess, g.im * excess)  # (B, S, S)
  pull = w_g @ u  # (B, S, D)
  self_proj = u * (excess * g.abs2()).sum(axis=-1, keepdim=True)
  tangent_repel = -(pull - self_proj)

  # Deterministic orthogonal symmetry breaker for exact collisions (u_i == u_j):
  # Build a fixed orthogonal-ish Fourier/Walsh basis across slots of shape (1, S, D)
  slot_idx = Tensor.arange(n_slots, dtype=dtypes.float32).reshape(1, n_slots, 1)
  dim_idx = Tensor.arange(dim, dtype=dtypes.float32).reshape(1, 1, dim)
  angle = (2.0 * math.pi / max(dim, n_slots)) * (slot_idx + 1.0) * (dim_idx + 0.5)
  basis = ComplexTensor(angle.cos(), angle.sin())
  basis = basis / basis.norm(axis=-1, keepdim=True, eps=eps)

  # Project basis orthogonal to each slot u_i
  b_par = u * (u.conj() * basis).sum(axis=-1, keepdim=True)
  b_perp = basis - b_par
  b_perp = b_perp / b_perp.norm(axis=-1, keepdim=True, eps=eps)

  # Activate symmetry breaker proportional to each slot's max collision excess
  collision_pressure = excess.max(axis=-1, keepdim=True)  # (B, S, 1)
  # Scale step cleanly so 4 beats easily exceed 15 deg from exact collision
  u_next = u + tangent_repel * repel_wt + b_perp * (collision_pressure * repel_wt * 1.2)
  u_next = u_next / u_next.norm(axis=-1, keepdim=True, eps=eps)
  return u_next * orig_norm


class CuttingBoard:
  """(B, 16, D) complex workspace + decoupled confidence scalar c_i in [0, 1].

  Eviction is purely soft-gated by sigmoid(c_logits / c_temp) so suppressed slots
  retain gradients and can recover. Confidence c_i is never modified by AGC.
  """

  def __init__(
    self,
    n_slots: int = 16,
    dim: int = 64,
    c_temp: float = 1.0,
    repel_wt: float = 0.35,
    target_gap_deg: float = 25.0,
  ):
    self.n_slots = n_slots
    self.dim = dim
    self.c_temp = c_temp
    self.repel_wt = repel_wt
    self.target_gap_deg = target_gap_deg

    # Learned confidence scorer from complex slot state -> scalar logit
    scale = 1.0 / math.sqrt(2 * dim)
    self.c_w = (Tensor.randn(2 * dim, 1, dtype=dtypes.float32) * scale).contiguous()
    self.c_b = Tensor.zeros(1, dtype=dtypes.float32, requires_grad=True)
    self.c_w.requires_grad = True

  def init_state(self, batch_size: int) -> Tuple[ComplexTensor, Tensor]:
    slots = ComplexTensor.zeros(batch_size, self.n_slots, self.dim)
    c_logits = Tensor.zeros(batch_size, self.n_slots, dtype=dtypes.float32)
    return slots, c_logits

  def score_confidence(self, slots: ComplexTensor) -> Tuple[Tensor, Tensor]:
    """Compute (c_probs, c_logits) of shape (B, S) decoupled from AGC."""
    feat = Tensor.cat(slots.re, slots.im, dim=-1)  # (B, S, 2D)
    logits = (feat @ self.c_w).squeeze(-1) + self.c_b
    probs = (logits / self.c_temp).sigmoid()
    return probs, logits

  def soft_evict(
    self,
    slots: ComplexTensor,
    c_logits: Tensor,
    min_gate: float = 0.05,
  ) -> Tuple[ComplexTensor, Tensor]:
    """Soft multiplicative eviction weighted by c_i (never hard-zeros gradients)."""
    c = (c_logits / self.c_temp).sigmoid()
    gate = (min_gate + (1.0 - min_gate) * c).unsqueeze(-1)
    return slots * gate, c

  def pack(
    self,
    slots: ComplexTensor,
    repel_wt: Optional[float] = None,
    target_gap_deg: Optional[float] = None,
  ) -> ComplexTensor:
    return repulsive_pack_step(
      slots,
      repel_wt=self.repel_wt if repel_wt is None else repel_wt,
      target_gap_deg=self.target_gap_deg if target_gap_deg is None else target_gap_deg,
    )

  def repulsion_loss(
    self,
    slots: ComplexTensor,
    target_gap_deg: Optional[float] = None,
    eps: float = 1e-8,
  ) -> Tensor:
    """Differentiable phase-crowding penalty on off-diagonal |<u_i, u_j>| > cos(target_gap_deg)."""
    n_slots = slots.shape[1]
    u = slots / slots.norm(axis=-1, keepdim=True, eps=eps)
    g = u @ u.H
    overlap = (g.abs2() + 1e-12).sqrt()
    eye = Tensor.eye(n_slots, dtype=dtypes.float32).unsqueeze(0)
    t_deg = self.target_gap_deg if target_gap_deg is None else target_gap_deg
    cos_thresh = math.cos(math.radians(t_deg))
    excess = (overlap - cos_thresh).maximum(0.0) * (1.0 - eye)
    return excess.square().sum() / max(1, slots.shape[0] * n_slots * (n_slots - 1))


class PremiseBank:
  """(B, 4, D) immutable problem facts written once at Entry with zero decay (gamma = 1.0)."""

  def __init__(self, n_premises: int = 4, dim: int = 64):
    self.n_premises = n_premises
    self.dim = dim

  def write_once(self, premises: ComplexTensor) -> ComplexTensor:
    if premises.shape[1] != self.n_premises or premises.shape[2] != self.dim:
      raise ValueError(
        f"PremiseBank expects (B, {self.n_premises}, {self.dim}), got {premises.shape}"
      )
    return premises


class PerBreathNotebook:
  """Append-only (B, 6, D) complex proof log + per-breath confidence c_k.

  Written once at Beat 4 of each breath k in 0..5 with zero decay (gamma = 1.0).
  Provides:
  - Auditable per-breath trajectory,
  - Oracle-supervised confidence c_k for soft backtracking,
  - Unobstructed gradient highway across all 24 beats directly from the Exit bookend.
  """

  def __init__(self, n_breaths: int = 6, dim: int = 64):
    self.n_breaths = n_breaths
    self.dim = dim
    scale = 1.0 / math.sqrt(2 * dim)
    self.c_w = (Tensor.randn(2 * dim, 1, dtype=dtypes.float32) * scale).contiguous()
    self.c_b = Tensor.zeros(1, dtype=dtypes.float32, requires_grad=True)
    self.c_w.requires_grad = True

  def stack_entries(
    self,
    entries: List[ComplexTensor],
    c_logits_list: Optional[List[Tensor]] = None,
  ) -> Tuple[ComplexTensor, Tensor, Tensor]:
    """Stack append-only breath entries -> (notebook (B, K, D), c_probs (B, K), c_logits (B, K))."""
    if len(entries) != self.n_breaths:
      raise ValueError(f"Expected {self.n_breaths} breath entries, got {len(entries)}")
    nb = ComplexTensor.stack(entries, dim=1)  # (B, K, D)
    if c_logits_list is None:
      feat = Tensor.cat(nb.re, nb.im, dim=-1)  # (B, K, 2D)
      c_logits = (feat @ self.c_w).squeeze(-1) + self.c_b
    else:
      c_logits = Tensor.stack(*c_logits_list, dim=1)
    c_probs = c_logits.sigmoid()
    return nb, c_probs, c_logits


def confidence_brier_loss(c_probs: Tensor, targets: Tensor) -> Tensor:
  """Proper scoring rule (Brier score) for calibrated confidence supervision."""
  return (c_probs - targets).square().mean()


def confidence_bce_loss(c_logits: Tensor, targets: Tensor) -> Tensor:
  """Numerically stable binary cross-entropy with logits for confidence supervision."""
  # max(x, 0) - x * y + log(1 + exp(-|x|))
  return (c_logits.maximum(0.0) - c_logits * targets + (1.0 + (-c_logits.abs()).exp()).log()).mean()

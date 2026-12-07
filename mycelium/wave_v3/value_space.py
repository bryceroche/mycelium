"""Shared Wave-In / Wave-Out Concept Value Space for Mycelium Wave V3 Step 1.

Maps elements x in Z_P onto the universal (P-1)-dimensional regular Fourier simplex:
  Phi[x] = [cos(2*pi*h*x/P), sin(2*pi*h*x/P)]_{h=1..H} / sqrt(H),   H = (P-1)//2.

Properties:
  - Fixed universal coordinate dial (outside get_parameters, zero arithmetic tables).
  - Exact unit norm ||Phi[x]||_2 = 1 and uniform simplex separation <Phi[x], Phi[y]> = -1/(P-1) for x != y.
  - Every affine transformation over Z_P (add(b), mul(a), inv_mul(a), neg()) is an exact
    non-commuting orthogonal operator in O(P-1) acting on this exact same shared space.
  - Supports three frozen rollout cleanup modes:
      * unsnapped: pure continuous wave-out -> wave-in
      * soft_snap: differentiable Autotune softmax(beta * v @ Phi^T) @ Phi
      * hard_snap: Juliet projective measurement argmax_y <v, Phi[y]> -> Phi[y*]
"""
from __future__ import annotations
import math
import numpy as np
from tinygrad import Tensor, Device, dtypes


class ConceptSimplex:
  """Universal Fourier simplex value interface over Z_P (shared across all concepts & operators)."""

  def __init__(self, p: int = 23, device: str | None = None):
    if p < 3 or p % 2 == 0:
      raise ValueError(f"ConceptSimplex requires an odd prime P >= 3, got {p}")
    self.p = int(p)
    self.h = (self.p - 1) // 2
    self.dim = 2 * self.h  # P - 1 (22 for P = 23)
    self.device = device or Device.DEFAULT

    # Universal Fourier clock coordinates (no arithmetic tables; pure circle coordinates)
    phi = np.zeros((self.p, self.dim), dtype=np.float32)
    inv_sqrt_h = 1.0 / math.sqrt(float(self.h))
    for x in range(self.p):
      for h_idx in range(self.h):
        ang = 2.0 * math.pi * float(h_idx + 1) * float(x) / float(self.p)
        phi[x, h_idx] = math.cos(ang) * inv_sqrt_h
        phi[x, self.h + h_idx] = math.sin(ang) * inv_sqrt_h

    self.phi_np = phi  # (P, D)
    self.phi = Tensor(phi, device=self.device, requires_grad=False).realize()
    self.phi_t = Tensor(phi.T.copy(), device=self.device, requires_grad=False).realize()

  def logits(self, v: Tensor, beta: float = 12.0) -> Tensor:
    """Conjugate unbinding inner-product logits against all P centroids: (..., D) -> (..., P)."""
    return (v @ self.phi_t) * float(beta)

  def soft_snap(self, v: Tensor, beta: float = 12.0) -> Tensor:
    """Differentiable Autotune cleanup onto the convex hull of Concept centroids."""
    probs = self.logits(v, beta=beta).softmax(axis=-1)
    return probs @ self.phi

  def hard_snap_np(self, v_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Juliet projective measurement: snap (..., D) onto exact nearest Concept centroid."""
    scores = v_np @ self.phi_np.T  # (..., P)
    y_idx = scores.argmax(axis=-1).astype(np.int32)
    return self.phi_np[y_idx], y_idx

  def soft_snap_np(self, v_np: np.ndarray, beta: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """NumPy Autotune soft-snap for frozen multi-hop evaluation."""
    sc = (v_np @ self.phi_np.T) * float(beta)
    sc = sc - sc.max(axis=-1, keepdims=True)
    ex = np.exp(sc)
    probs = ex / ex.sum(axis=-1, keepdims=True)
    y_idx = probs.argmax(axis=-1).astype(np.int32)
    return probs @ self.phi_np, y_idx

  def unsnapped_decode_np(self, v_np: np.ndarray) -> np.ndarray:
    """Decode nearest Concept index without modifying wave state v."""
    return (v_np @ self.phi_np.T).argmax(axis=-1).astype(np.int32)

  def centroid_closure_loss(self, v: Tensor, beta: float = 12.0) -> Tensor:
    """Unsupervised Centroid-Set Closure loss (zero answer labels):
    encourages every transformed centroid to land sharply on *some* valid centroid in Phi.
    """
    logits = self.logits(v, beta=beta)
    probs = logits.softmax(axis=-1)
    log_probs = logits.log_softmax(axis=-1)
    entropy = -(probs * log_probs).sum(axis=-1).mean() / math.log(float(self.p))
    snapped = probs @ self.phi
    residual = (v - snapped).square().sum(axis=-1).mean()
    return entropy + residual

"""Generic Composable Wave-In / Wave-Out Transformation Trees & Zero-Label Nursery Loss (Wave V3 Step 1).

Both A1/A2 (HouseholderTransformTree) and A3 (MatchedMLPTransformTree) implement the exact same
shared value interface over ConceptSimplex (D = P-1 = 22 for P = 23):
  - 68 elementary operators:
      * add(b)     for b in 0..P-1   (23 ops)
      * mul(a)     for a in 1..P-1   (22 ops)
      * inv_mul(a) for a in 1..P-1   (22 ops)
      * neg()                        ( 1 op )
  - ZERO per-operator structural bias in HouseholderTransformTree:
      Every operator is parameterized identically as a product of D learned Householder reflections
      times a single learned parity sign s = tanh(alpha) in [-1, 1] on coordinate 0 so each operator
      continuously discovers its own determinant parity det(T) in {+1, -1} (Zolotarev's lemma)
      spanning the full orthogonal group O(D) with zero hardcoded math.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave_v3.value_space import ConceptSimplex


@dataclass(frozen=True)
class OperatorSpec:
  """Canonical indexing of all 3P - 1 elementary operators over Z_P."""
  p: int = 23

  @property
  def n_ops(self) -> int:
    return 3 * self.p - 1  # 23 add + 22 mul + 22 inv_mul + 1 neg = 68

  def add_id(self, b: int) -> int:
    return int(b) % self.p

  def mul_id(self, a: int) -> int:
    assert 1 <= a < self.p
    return self.p + (int(a) - 1)

  def inv_mul_id(self, a: int) -> int:
    assert 1 <= a < self.p
    return 2 * self.p - 1 + (int(a) - 1)

  @property
  def neg_id(self) -> int:
    return 3 * self.p - 2

  def apply_oracle(self, op_id: int, x: int) -> int:
    """Ground-truth Z_P arithmetic for dataset generation & held-out evaluation only."""
    p = self.p
    if 0 <= op_id < p:
      return (x + op_id) % p
    if p <= op_id < 2 * p - 1:
      a = op_id - p + 1
      return (a * x) % p
    if 2 * p - 1 <= op_id < 3 * p - 2:
      a = op_id - (2 * p - 1) + 1
      return (pow(a, -1, p) * x) % p
    if op_id == self.neg_id:
      return (-x) % p
    raise ValueError(f"Unknown op_id: {op_id}")

  def op_name(self, op_id: int) -> str:
    p = self.p
    if 0 <= op_id < p:
      return f"add({op_id})"
    if p <= op_id < 2 * p - 1:
      return f"mul({op_id - p + 1})"
    if 2 * p - 1 <= op_id < 3 * p - 2:
      return f"inv_mul({op_id - (2 * p - 1) + 1})"
    if op_id == self.neg_id:
      return "neg()"
    return f"op({op_id})"


_HOUSEHOLDER_CACHE: Dict[Tuple[int, str], Tuple[Tensor, Tensor]] = {}


def _get_householder_consts(dim: int, device: str) -> Tuple[Tensor, Tensor]:
  key = (dim, device)
  if key not in _HOUSEHOLDER_CACHE:
    eye = Tensor.eye(dim, device=device, dtype=dtypes.float32, requires_grad=False).realize()
    c0 = np.zeros((1, dim, 1), dtype=np.float32)
    c0[0, 0, 0] = 1.0
    c0_mask = Tensor(c0, device=device, requires_grad=False).realize()
    _HOUSEHOLDER_CACHE[key] = (eye, c0_mask)
  return _HOUSEHOLDER_CACHE[key]


class HouseholderTransformTree:
  """Generic O(D) Transformation Tree built solely from learned Householder reflections + parity scalar.

  Total parameters for P=23 (N_OPS=68, D=22, K=22):
    68 * 22 * 22 + 68 = 32,980 parameters.
  """

  def __init__(self, spec: OperatorSpec, n_reflections: int | None = None):
    self.spec = spec
    self.p = spec.p
    self.dim = spec.p - 1
    self.n_ops = spec.n_ops
    self.n_reflections = int(n_reflections) if n_reflections is not None else self.dim

    # Learned Householder reflection vectors u: (N_OPS, K, D)
    self.householder_u = (
      Tensor.randn(self.n_ops, self.n_reflections, self.dim, dtype=dtypes.float32) * 0.5
    ).contiguous()
    self.householder_u.requires_grad = True

    # Learned parity scalar alpha per operator: s = tanh(alpha) in [-1, 1] on coord 0
    # Starts near 0 so each operator freely discovers det = +1 (SO(D)) or det = -1 (O(D)\SO(D))
    self.parity_alpha = (Tensor.randn(self.n_ops, dtype=dtypes.float32) * 0.05).contiguous()
    self.parity_alpha.requires_grad = True
    _get_householder_consts(self.dim, Device.DEFAULT)

  def count_parameters(self) -> int:
    return sum(int(p.numel()) for p in get_parameters(self))

  def all_matrices(self, hard_parity: bool = False) -> Tensor:
    """Materialize all N_OPS orthogonal matrices of shape (N_OPS, D, D) via Householder product."""
    eye_d, c0_mask = _get_householder_consts(self.dim, self.householder_u.device)
    # M starts as identity (N_OPS, D, D)
    m = eye_d.unsqueeze(0).expand(self.n_ops, self.dim, self.dim)
    for k in range(self.n_reflections):
      u = self.householder_u[:, k, :]  # (N_OPS, D)
      u_hat = u / (u.square().sum(axis=-1, keepdim=True) + 1e-8).sqrt()
      proj = u_hat.unsqueeze(1) @ m    # (N_OPS, 1, D)
      m = m - 2.0 * (u_hat.unsqueeze(2) @ proj)

    if hard_parity:
      s = ((self.parity_alpha >= 0.0).cast(dtypes.float32) * 2.0 - 1.0).reshape(self.n_ops, 1, 1)
    else:
      s = self.parity_alpha.tanh().reshape(self.n_ops, 1, 1)
    # Apply learned parity multiplier on row 0: diag(s, 1, ..., 1) @ M
    row_scale = (1.0 - c0_mask) + c0_mask * s  # (N_OPS, D, 1)
    return m * row_scale

  def parity_unitarity_loss(self) -> Tensor:
    """Soft push for s = tanh(alpha) to saturate to +-1 so M lies strictly in O(D)."""
    s = self.parity_alpha.tanh()
    return (1.0 - s.square()).square().mean()

  def apply_all_to_centroids(self, simplex: ConceptSimplex, hard_parity: bool = False) -> Tuple[Tensor, Tensor]:
    """Apply all N_OPS operators to all P centroids in one batched matmul.

    Returns:
      out_all: (N_OPS, P, D) transformed wave states
      mats:    (N_OPS, D, D) materialized orthogonal matrices
    """
    mats = self.all_matrices(hard_parity=hard_parity)  # (N_OPS, D, D)
    # Phi: (P, D) -> (1, P, D) @ (N_OPS, D, D)^T = (N_OPS, P, D)
    out_all = simplex.phi.unsqueeze(0).expand(self.n_ops, self.p, self.dim) @ mats.transpose(-1, -2)
    return out_all, mats

  def apply_sequence_to_centroids(self, mats: Tensor, op_a: int, op_b: int, simplex: ConceptSimplex) -> Tensor:
    """Compute T_{op_a}(T_{op_b}(Phi)) of shape (P, D) using materialized mats."""
    v1 = simplex.phi @ mats[op_b].transpose(-1, -2)
    return v1 @ mats[op_a].transpose(-1, -2)

  def max_unitarity_error(self) -> float:
    """Measure max_{op} ||T^T T - I||_F with hard parity snapped to +-1."""
    mats_np = self.all_matrices(hard_parity=True).numpy()  # (N_OPS, D, D)
    eye = np.eye(self.dim, dtype=np.float32)
    errs = [float(np.linalg.norm(mats_np[i].T @ mats_np[i] - eye)) for i in range(self.n_ops)]
    return max(errs)


class MatchedMLPTransformTree:
  """Parameter-matched flat residual MLP control (Arm A3) on the exact same 22-dim wave interface."""

  def __init__(self, spec: OperatorSpec, op_emb_dim: int = 32, hidden_dim: int = 400):
    self.spec = spec
    self.p = spec.p
    self.dim = spec.p - 1
    self.n_ops = spec.n_ops
    self.op_emb_dim = int(op_emb_dim)
    self.hidden_dim = int(hidden_dim)

    self.op_emb = (Tensor.randn(self.n_ops, self.op_emb_dim, dtype=dtypes.float32) * 0.2).contiguous()
    in_dim = self.dim + self.op_emb_dim
    self.w1 = (Tensor.randn(in_dim, self.hidden_dim, dtype=dtypes.float32) * (1.0 / math.sqrt(in_dim))).contiguous()
    self.b1 = Tensor.zeros(self.hidden_dim, dtype=dtypes.float32, requires_grad=True)
    self.w2 = (Tensor.randn(self.hidden_dim, self.dim, dtype=dtypes.float32) * (1.0 / math.sqrt(self.hidden_dim))).contiguous()
    self.b2 = Tensor.zeros(self.dim, dtype=dtypes.float32, requires_grad=True)
    self.op_emb.requires_grad = True
    self.w1.requires_grad = True
    self.w2.requires_grad = True

  def count_parameters(self) -> int:
    return sum(int(p.numel()) for p in get_parameters(self))

  def apply_batch_ops(self, v: Tensor, op_emb_batch: Tensor) -> Tensor:
    """Apply residual MLP transition: v (..., D), op_emb_batch (..., E) -> (..., D)."""
    x = Tensor.cat(v, op_emb_batch, dim=-1)
    h = (x @ self.w1 + self.b1).silu()
    return v + (h @ self.w2 + self.b2)

  def apply_all_to_centroids(self, simplex: ConceptSimplex) -> Tensor:
    """Evaluate all (N_OPS, P, D) transitions in one batched forward pass."""
    v = simplex.phi.unsqueeze(0).expand(self.n_ops, self.p, self.dim)
    e = self.op_emb.unsqueeze(1).expand(self.n_ops, self.p, self.op_emb_dim)
    return self.apply_batch_ops(v, e)

  def apply_one_op_np(self, v_np: np.ndarray, op_id: int, cache: Dict[str, np.ndarray]) -> np.ndarray:
    """Fast NumPy single-hop inference for frozen multi-hop rollouts."""
    emb = cache["op_emb"][op_id]  # (E,)
    eb = np.broadcast_to(emb, (v_np.shape[0], emb.shape[0]))
    x = np.concatenate([v_np, eb], axis=-1)
    z = x @ cache["w1"] + cache["b1"]
    h = z / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))  # SiLU
    return v_np + (h @ cache["w2"] + cache["b2"])

  def export_np_cache(self) -> Dict[str, np.ndarray]:
    return {
      "op_emb": self.op_emb.numpy(),
      "w1": self.w1.numpy(),
      "b1": self.b1.numpy(),
      "w2": self.w2.numpy(),
      "b2": self.b2.numpy(),
    }


def compute_nursery_loss(
  model: HouseholderTransformTree | MatchedMLPTransformTree,
  simplex: ConceptSimplex,
  out_all: Tensor,
  mats: Tensor | None,
  pair_idx_add: Tensor,
  pair_idx_mul: Tensor,
  beta: float = 12.0,
) -> Tuple[Tensor, Dict[str, Tensor]]:
  """Zero-Label Algebraic-Grammar Nursery Loss (uses ZERO target answer labels).

  Terms:
    1. Reversibility:   T_inv(a) T_mul(a) Phi = Phi, T_mul(a) T_inv(a) Phi = Phi, T_add(P-b) T_add(b) Phi = Phi
    2. Involution & Id: R_neg^2 Phi = Phi, T_add(0) Phi = Phi, T_mul(1) Phi = Phi, T_inv(1) Phi = Phi
    3. Commutativity:   T_add(b1) T_add(b2) Phi = T_add(b2) T_add(b1) Phi,
                        T_mul(a1) T_mul(a2) Phi = T_mul(a2) T_mul(a1) Phi
    4. Centroid Closure (unsupervised): every T(Phi) lands sharply on some valid centroid in Phi.
  """
  spec = model.spec
  p = spec.p
  dim = simplex.dim
  phi = simplex.phi  # (P, D)

  # Pre-build index constants for reversibility (no Tensor.gather — pure matmul selection via fixed one-hots)
  if isinstance(model, HouseholderTransformTree) and mats is not None:
    # Fast exact batched composition using materialized (N_OPS, D, D) orthogonal matrices!
    # 1. Reversibility: mul(1..P-1) <-> inv_mul(1..P-1), add(1..P-1) <-> add(P-1..1)
    eye_d, _ = _get_householder_consts(dim, mats.device)
    m_mul = mats[p : 2 * p - 1]          # (P-1, D, D)
    m_inv = mats[2 * p - 1 : 3 * p - 2]  # (P-1, D, D)
    eye_b = eye_d.unsqueeze(0)           # (1, D, D)
    # Divide matrix Frobenius^2 by dim so scale matches exact unit-vector ||(M1-M2)v||^2 (apples-to-apples with MLP!)
    inv_d = 1.0 / float(dim)
    loss_rev_mul = (
      (m_inv @ m_mul - eye_b).square().sum(axis=(-1, -2)).mean()
      + (m_mul @ m_inv - eye_b).square().sum(axis=(-1, -2)).mean()
    ) * inv_d
    # add(b) and add(P-b) for b = 1..P-1
    m_add_pos = mats[1:p]                      # (P-1, D, D)
    m_add_neg = mats[1:p].flip(axis=0)         # (P-1, D, D) -> add(P-1), ..., add(1)
    loss_rev_add = (m_add_neg @ m_add_pos - eye_b).square().sum(axis=(-1, -2)).mean() * inv_d
    loss_rev = loss_rev_mul + loss_rev_add

    # 2. Involution & Identity
    m_neg = mats[spec.neg_id]  # (D, D)
    loss_invol = (m_neg @ m_neg - eye_d).square().sum() * inv_d
    loss_id = (
      (mats[spec.add_id(0)] - eye_d).square().sum()
      + (mats[spec.mul_id(1)] - eye_d).square().sum()
      + (mats[spec.inv_mul_id(1)] - eye_d).square().sum()
    ) * (inv_d / 3.0)

    # 3. Abelian Subgroup Commutativity on sampled pairs (passed as one-hot selectors (B, N_OPS))
    # pair_idx_add: (B, 2, N_OPS) one-hots; pair_idx_mul: (B, 2, N_OPS) one-hots
    m_flat = mats.reshape(spec.n_ops, dim * dim)
    ma1 = (pair_idx_add[:, 0, :] @ m_flat).reshape(-1, dim, dim)
    ma2 = (pair_idx_add[:, 1, :] @ m_flat).reshape(-1, dim, dim)
    mm1 = (pair_idx_mul[:, 0, :] @ m_flat).reshape(-1, dim, dim)
    mm2 = (pair_idx_mul[:, 1, :] @ m_flat).reshape(-1, dim, dim)
    loss_comm = (
      (ma1 @ ma2 - ma2 @ ma1).square().sum(axis=(-1, -2)).mean()
      + (mm1 @ mm2 - mm2 @ mm1).square().sum(axis=(-1, -2)).mean()
    ) * inv_d
    loss_parity = model.parity_unitarity_loss()
  else:
    # Equivalent Nursery Loss for MatchedMLPTransformTree evaluated across all P centroids
    assert isinstance(model, MatchedMLPTransformTree)
    e_mul = model.op_emb[p : 2 * p - 1].unsqueeze(1).expand(p - 1, p, model.op_emb_dim)
    e_inv = model.op_emb[2 * p - 1 : 3 * p - 2].unsqueeze(1).expand(p - 1, p, model.op_emb_dim)
    v_mul = out_all[p : 2 * p - 1]          # (P-1, P, D)
    v_inv = out_all[2 * p - 1 : 3 * p - 2]  # (P-1, P, D)
    phi_b = phi.unsqueeze(0).expand(p - 1, p, dim)
    loss_rev_mul = (
      (model.apply_batch_ops(v_mul, e_inv) - phi_b).square().sum(axis=-1).mean()
      + (model.apply_batch_ops(v_inv, e_mul) - phi_b).square().sum(axis=-1).mean()
    )
    e_add_neg = model.op_emb[1:p].flip(axis=0).unsqueeze(1).expand(p - 1, p, model.op_emb_dim)
    v_add_pos = out_all[1:p]
    loss_rev_add = (model.apply_batch_ops(v_add_pos, e_add_neg) - phi_b).square().sum(axis=-1).mean()
    loss_rev = loss_rev_mul + loss_rev_add

    # Involution & Identity
    e_neg = model.op_emb[spec.neg_id].reshape(1, model.op_emb_dim).expand(p, model.op_emb_dim)
    loss_invol = (model.apply_batch_ops(out_all[spec.neg_id], e_neg) - phi).square().sum(axis=-1).mean()
    loss_id = (
      (out_all[spec.add_id(0)] - phi).square().sum(axis=-1).mean()
      + (out_all[spec.mul_id(1)] - phi).square().sum(axis=-1).mean()
      + (out_all[spec.inv_mul_id(1)] - phi).square().sum(axis=-1).mean()
    ) / 3.0

    # Abelian Subgroup Commutativity via one-hot operator selectors
    n_pairs = pair_idx_add.shape[0]
    ea1 = (pair_idx_add[:, 0, :] @ model.op_emb).unsqueeze(1).expand(n_pairs, p, model.op_emb_dim)
    ea2 = (pair_idx_add[:, 1, :] @ model.op_emb).unsqueeze(1).expand(n_pairs, p, model.op_emb_dim)
    em1 = (pair_idx_mul[:, 0, :] @ model.op_emb).unsqueeze(1).expand(n_pairs, p, model.op_emb_dim)
    em2 = (pair_idx_mul[:, 1, :] @ model.op_emb).unsqueeze(1).expand(n_pairs, p, model.op_emb_dim)
    phi_p = phi.unsqueeze(0).expand(n_pairs, p, dim)
    a12 = model.apply_batch_ops(model.apply_batch_ops(phi_p, ea2), ea1)
    a21 = model.apply_batch_ops(model.apply_batch_ops(phi_p, ea1), ea2)
    m12 = model.apply_batch_ops(model.apply_batch_ops(phi_p, em2), em1)
    m21 = model.apply_batch_ops(model.apply_batch_ops(phi_p, em1), em2)
    loss_comm = (a12 - a21).square().sum(axis=-1).mean() + (m12 - m21).square().sum(axis=-1).mean()
    loss_parity = Tensor(0.0, device=phi.device, dtype=dtypes.float32)

  # 4. Unsupervised Centroid-Set Closure on ALL 68 ops x 23 centroids (zero answer labels!)
  loss_closure = simplex.centroid_closure_loss(out_all, beta=beta)

  total = loss_rev + loss_invol + loss_id + loss_comm + loss_closure + 0.5 * loss_parity
  return total, {
    "nursery_total": total,
    "rev": loss_rev,
    "invol": loss_invol,
    "id": loss_id,
    "comm": loss_comm,
    "closure": loss_closure,
    "parity": loss_parity,
  }

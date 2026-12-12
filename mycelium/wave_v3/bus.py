"""Shared Multi-Slot Wave Bus, Engineering Checks E1a/E1b, & Frozen Step-1 Executor (Wave V3 Step 2).

Implements:
  - SharedWaveBus: superposes K ConceptSimplex waves (D_val=22) onto a shared bus of width D_bus
    via either QR/Welch near-orthogonal subspaces (qr_welch) or equal-width random keys (random_gaussian).
  - Engineering Check E1a: Equal-width crowded bus scaling (D_bus in {64, 128}, K in {2, 4, 6, 8})
    where 22*K > D_bus genuinely crowds the bus.
  - Engineering Check E1b: Equal-width (D_key=32) §4 Factor-Collision test comparing Disjoint
    [Role ⊕ Clock] subspaces vs. Summed Scalar Phase [Role · Clock] under +-30 deg opposite drift.
  - FrozenStep1Executor: executes 2-node and 3-node DAG wirings strictly through frozen Step-1
    HouseholderTransformTree matrices over the crowded D_bus=128 bus with Juliet Hard-Snap per hop.
  - Exhaustive CPU induction enumeration ceiling (S2-Ind) with M_obs=6 nonzero observations.
"""
from __future__ import annotations
import math
import time
from typing import Dict, List, Sequence, Tuple
import numpy as np

from mycelium.wave_v3.value_space import ConceptSimplex
from mycelium.wave_v3.operators import OperatorSpec

OP_ADD = 0
OP_SUB = 1
OP_MUL = 2
OP_NOP = 3
BIN_OP_NAMES = ("ADD", "SUB", "MUL", "NOP")


def _build_qr_welch_subspaces(n_roles: int, d_bus: int, d_val: int, seed: int = 101, iters: int = 60) -> np.ndarray:
  """Build n_roles isometric frames Q_r in R^{d_bus x d_val} (Q_r^T Q_r = I) minimizing cross-talk.

  When n_roles * d_val <= d_bus, frames are strictly mutually orthogonal (Q_r^T Q_s = 0).
  When n_roles * d_val > d_bus (crowded regime), alternating Welch/Grassmannian projection minimizes
  maximum cross-subspace interference while keeping every individual Q_r strictly isometric.
  """
  rng = np.random.default_rng(seed)
  if n_roles * d_val <= d_bus:
    q_big, _ = np.linalg.qr(rng.normal(size=(d_bus, n_roles * d_val)).astype(np.float64))
    qs = np.stack([q_big[:, r * d_val : (r + 1) * d_val] for r in range(n_roles)], axis=0)
    return qs.astype(np.float32)

  # Crowded regime: pack into Grassmannian near-orthogonal frames via alternating Gram shrinkage
  # Stack all columns into A of shape (d_bus, n_roles * d_val)
  m = n_roles * d_val
  a = rng.normal(size=(d_bus, m)).astype(np.float64)
  # Orthonormalize each block initially
  for r in range(n_roles):
    q_r, _ = np.linalg.qr(a[:, r * d_val : (r + 1) * d_val])
    a[:, r * d_val : (r + 1) * d_val] = q_r

  # Alternating projection toward tight frame (A A^T = (m / d_bus) I) and block isometry (Q_r^T Q_r = I)
  target_scale = math.sqrt(float(m) / float(d_bus))
  for _ in range(iters):
    # 1. Project rows onto tight frame (polar factor of A^T)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    a = (u @ vt) * target_scale
    # 2. Re-orthonormalize each role block Q_r
    for r in range(n_roles):
      q_r, _ = np.linalg.qr(a[:, r * d_val : (r + 1) * d_val])
      a[:, r * d_val : (r + 1) * d_val] = q_r

  qs = np.stack([a[:, r * d_val : (r + 1) * d_val] for r in range(n_roles)], axis=0)
  return qs.astype(np.float32)


def _build_random_gaussian_keys(n_roles: int, d_bus: int, d_val: int, seed: int = 101) -> np.ndarray:
  """Unstructured normalized random Gaussian projections of equal width (d_bus x d_val)."""
  rng = np.random.default_rng(seed)
  raw = rng.normal(size=(n_roles, d_bus, d_val)).astype(np.float32)
  # Column unit-norm normalization so energy matches Q_r^T Q_r ~ I in expectation
  norms = np.linalg.norm(raw, axis=1, keepdims=True) + 1e-8
  return raw / norms


class SharedWaveBus:
  """Multi-slot superposed wave bus over ConceptSimplex values."""

  def __init__(
    self,
    simplex: ConceptSimplex,
    d_bus: int = 128,
    n_roles: int = 9,
    mode: str = "qr_welch",
    seed: int = 101,
  ):
    self.simplex = simplex
    self.d_val = simplex.dim
    self.d_bus = int(d_bus)
    self.n_roles = int(n_roles)
    self.mode = mode
    if mode == "qr_welch":
      self.q = _build_qr_welch_subspaces(n_roles, d_bus, self.d_val, seed=seed)
    elif mode == "random_gaussian":
      self.q = _build_random_gaussian_keys(n_roles, d_bus, self.d_val, seed=seed)
    else:
      raise ValueError(f"Unknown bus mode: {mode}")

  def write_slots(self, slot_vals: np.ndarray, active_k: int | None = None) -> np.ndarray:
    """Superpose (N, K) integer values onto the shared bus -> (N, D_bus)."""
    k = slot_vals.shape[1] if active_k is None else int(active_k)
    # waves: (N, K, D_val)
    waves = self.simplex.phi_np[slot_vals[:, :k]]
    # sum_{r=0}^{k-1} waves[:, r] @ Q[r]^T -> (N, D_bus)
    return np.einsum("nkd,kbd->nb", waves, self.q[:k])

  def write_register(self, bus_state: np.ndarray, role_idx: int, wave: np.ndarray) -> np.ndarray:
    """Superpose a computed wave (N, D_val) onto free register role_idx on the same bus."""
    return bus_state + (wave @ self.q[role_idx].T)

  def read_role(self, bus_state: np.ndarray, role_idx: int, snap: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Read role_idx from bus_state (N, D_bus) -> (wave (N, D_val), idx (N,))."""
    raw = bus_state @ self.q[role_idx]  # (N, D_val)
    if snap:
      return self.simplex.hard_snap_np(raw)
    return raw, self.simplex.unsnapped_decode_np(raw)


def run_e1_engineering_checks(simplex: ConceptSimplex, n_samples: int = 2000, seed: int = 777) -> Dict[str, object]:
  """Run E1a (equal-width crowded bus scaling) and E1b (equal-width §4 factor-collision check)."""
  rng = np.random.default_rng(seed)

  # --- E1a: Equal-width crowded bus readout (D_bus in {64, 128}, K in {2, 4, 6, 8}) ---
  e1a: Dict[str, Dict[str, Dict[str, float]]] = {}
  for d_bus in (64, 128):
    dk = f"D{d_bus}"
    e1a[dk] = {}
    for k in (2, 4, 6, 8):
      vals = rng.integers(0, simplex.p, size=(n_samples, k), dtype=np.int32)
      bus_qr = SharedWaveBus(simplex, d_bus=d_bus, n_roles=k, mode="qr_welch", seed=101)
      bus_rg = SharedWaveBus(simplex, d_bus=d_bus, n_roles=k, mode="random_gaussian", seed=101)
      rec: Dict[str, float] = {"crowding_ratio": round(float(simplex.dim * k) / float(d_bus), 2)}
      for sig in (0.0, 0.05):
        noise = rng.normal(0.0, sig, size=(n_samples, d_bus)).astype(np.float32) if sig > 0 else 0.0
        for label, bus in (("qr_welch", bus_qr), ("rand_gauss", bus_rg)):
          b_st = bus.write_slots(vals) + noise
          hits = 0
          for r in range(k):
            _, pred_r = bus.read_role(b_st, r, snap=True)
            hits += int((pred_r == vals[:, r]).sum())
          rec[f"{label}_sig{sig:.2f}"] = round(hits / float(n_samples * k), 4)
      e1a[dk][f"K{k}"] = rec

  # --- E1b: Actual §4 Factor-Collision Check at EQUAL key width D_key = 32 ---
  # Compare Disjoint [Role ⊕ Clock] (16 dims role + 16 dims clock, both must match)
  # vs. Summed Scalar Phase [Role · Clock] (32 dims where phase = theta_role + theta_clock)
  # under adversarial opposite drift (+30 deg role drift, -30 deg clock drift) on a STALE packet!
  d_half = 16
  n_trials = 2000
  drift_rad = math.radians(30.0)
  thresh = math.cos(math.radians(15.0))  # 15 deg acceptance cone (~0.966)

  # Build clean random phase keys for Role (r) and Clock (t)
  role_ang = rng.uniform(0.0, 2.0 * math.pi, size=(n_trials, d_half))
  clk_ang = rng.uniform(0.0, 2.0 * math.pi, size=(n_trials, d_half))
  # Stale packet with wrong role (+30 deg off) AND stale clock (-30 deg off)
  stale_role_ang = role_ang + drift_rad
  stale_clk_ang = clk_ang - drift_rad

  # 1. Summed Scalar Phase (D_key = 32 = 16 complex pairs = 32 real dims):
  #    key = exp(i * (role_ang + clk_ang)); stale = exp(i * (stale_role_ang + stale_clk_ang))
  #    Notice: (+30 deg) + (-30 deg) = 0 deg -> 100% phase cancellation!
  sum_query_phase = role_ang + clk_ang
  sum_stale_phase = stale_role_ang + stale_clk_ang
  sum_cos = np.cos(sum_query_phase - sum_stale_phase).mean(axis=-1)
  sum_fp_rate = float((sum_cos >= thresh).mean())

  # Also verify true-match acceptance rate (0 deg drift + small 5 deg noise)
  tiny_n1 = rng.normal(0.0, math.radians(5.0), size=(n_trials, d_half))
  tiny_n2 = rng.normal(0.0, math.radians(5.0), size=(n_trials, d_half))
  sum_tp_rate = float((np.cos(tiny_n1 + tiny_n2).mean(axis=-1) >= thresh).mean())

  # 2. Disjoint Subspaces [Role ⊕ Clock] (EQUAL width D_key = 32 = 8 complex role + 8 complex clock):
  r_half = d_half // 2
  disj_role_cos = np.cos(role_ang[:, :r_half] - stale_role_ang[:, :r_half]).mean(axis=-1)
  disj_clk_cos = np.cos(clk_ang[:, :r_half] - stale_clk_ang[:, :r_half]).mean(axis=-1)
  disj_fp_rate = float(((disj_role_cos >= thresh) & (disj_clk_cos >= thresh)).mean())
  disj_tp_r = np.cos(tiny_n1[:, :r_half]).mean(axis=-1)
  disj_tp_c = np.cos(tiny_n2[:, :r_half]).mean(axis=-1)
  disj_tp_rate = float(((disj_tp_r >= thresh) & (disj_tp_c >= thresh)).mean())

  e1b = {
    "d_key": 32,
    "opposite_drift_deg": 30.0,
    "accept_cone_deg": 15.0,
    "disjoint_role_xor_clock_fp_rate": round(disj_fp_rate, 4),
    "disjoint_role_xor_clock_tp_rate": round(disj_tp_rate, 4),
    "summed_phase_fp_rate": round(sum_fp_rate, 4),
    "summed_phase_tp_rate": round(sum_tp_rate, 4),
  }
  return {"E1a_equal_width_crowded_bus": e1a, "E1b_equal_width_factor_collision": e1b}


class FrozenStep1Executor:
  """Executes 2-step or 3-step DAG wirings strictly via frozen Step-1 Householder matrices on SharedWaveBus."""

  def __init__(
    self,
    simplex: ConceptSimplex,
    spec: OperatorSpec,
    mats_np: np.ndarray,
    d_bus: int = 128,
    n_input_slots: int = 6,
    bus_mode: str = "qr_welch",
    bus_seed: int = 101,
  ):
    self.simplex = simplex
    self.spec = spec
    self.p = spec.p
    self.mats_np = mats_np.astype(np.float32)  # (68, 22, 22) frozen Step-1 orthogonal matrices
    self.n_input_slots = int(n_input_slots)
    self.bus = SharedWaveBus(simplex, d_bus=d_bus, n_roles=n_input_slots + 3, mode=bus_mode, seed=bus_seed)

  def _apply_binary_frozen(self, v_a: np.ndarray, idx_b: np.ndarray, op: int) -> Tuple[np.ndarray, np.ndarray]:
    """Apply frozen Step-1 binary op (ADD/SUB/MUL) with Juliet Hard-Snap -> (wave (N, 22), idx (N,))."""
    n = v_a.shape[0]
    p = self.p
    if op == OP_ADD:
      op_ids = idx_b % p  # add(b)
      v_out = np.einsum("nij,nj->ni", self.mats_np[op_ids], v_a)
      return self.simplex.hard_snap_np(v_out)
    elif op == OP_SUB:
      op_ids = (-idx_b) % p  # add((-b) mod P)
      v_out = np.einsum("nij,nj->ni", self.mats_np[op_ids], v_a)
      return self.simplex.hard_snap_np(v_out)
    elif op == OP_MUL:
      # For b == 0 -> Phi[0]; for b in 1..P-1 -> frozen mul(b)
      safe_b = np.where(idx_b == 0, 1, idx_b)
      op_ids = p + (safe_b - 1)
      v_out = np.einsum("nij,nj->ni", self.mats_np[op_ids], v_a)
      v_snapped, y_idx = self.simplex.hard_snap_np(v_out)
      zero_mask = (idx_b == 0)
      if zero_mask.any():
        v_snapped = v_snapped.copy()
        y_idx = y_idx.copy()
        v_snapped[zero_mask] = self.simplex.phi_np[0]
        y_idx[zero_mask] = 0
      return v_snapped, y_idx
    else:
      raise ValueError(f"Unsupported binary op: {op}")

  def execute_wiring(
    self,
    slot_vals: np.ndarray,
    steps: Sequence[Tuple[int, int, int]],
  ) -> np.ndarray:
    """Execute one wiring [(op_m, lhs_ptr_m, rhs_ptr_m)]_{m=0..2} on batch slot_vals (N, 6) -> (N,) int32.

    Pointers: 0..5 = input bus slots, 6 = register r0 (output of step 0), 7 = register r1 (output of step 1).
    Every step reads from the shared crowded bus, applies the frozen Step-1 operator + Hard-Snap,
    and writes its result back to the next free register role on the same bus.
    """
    n = slot_vals.shape[0]
    bus_state = self.bus.write_slots(slot_vals, active_k=self.n_input_slots)
    last_idx = np.zeros((n,), dtype=np.int32)
    written_regs = set()

    for m, (op, lhs, rhs) in enumerate(steps):
      if op == OP_NOP:
        continue
      # Sanitize invalid register read (if Romeo predicts r0 before step 0, treat as slot 0 so execution never crashes)
      lhs_r = int(lhs) if (0 <= lhs < self.n_input_slots or lhs in written_regs) else 0
      rhs_r = int(rhs) if (0 <= rhs < self.n_input_slots or rhs in written_regs) else 0
      v_a, _ = self.bus.read_role(bus_state, lhs_r, snap=True)
      _, idx_b = self.bus.read_role(bus_state, rhs_r, snap=True)
      v_res, idx_res = self._apply_binary_frozen(v_a, idx_b, int(op))
      reg_role = self.n_input_slots + m  # 6, 7, 8
      bus_state = self.bus.write_register(bus_state, reg_role, v_res)
      written_regs.add(reg_role)
      last_idx = idx_res
    return last_idx


def oracle_execute_wiring(slot_vals: np.ndarray, steps: Sequence[Tuple[int, int, int]], p: int = 23) -> np.ndarray:
  """Ground-truth Z_P arithmetic oracle for functional-equivalence grading & dataset generation."""
  n = slot_vals.shape[0]
  regs = np.zeros((n, 9), dtype=np.int32)
  regs[:, :6] = slot_vals
  last = np.zeros((n,), dtype=np.int32)
  written = set(range(6))
  for m, (op, lhs, rhs) in enumerate(steps):
    if op == OP_NOP:
      continue
    lr = int(lhs) if lhs in written else 0
    rr = int(rhs) if rhs in written else 0
    a, b = regs[:, lr], regs[:, rr]
    if op == OP_ADD:
      res = (a + b) % p
    elif op == OP_SUB:
      res = (a - b) % p
    elif op == OP_MUL:
      res = (a * b) % p
    else:
      raise ValueError(op)
    regs[:, 6 + m] = res
    written.add(6 + m)
    last = res
  return last


def run_induction_enumeration_ceiling(
  n_problems: int = 100,
  m_obs: int = 6,
  p: int = 23,
  seed: int = 2026,
) -> Dict[str, object]:
  """S2-Ind labeled induction control: exhaustive CPU enumeration over Depth-2 wirings over K=4 slots.

  Uses M_obs=6 NONZERO inputs so union-bound false-accept rate over all ~1,200 depth-2 wirings is
  < 1200 * 22^{-6} ~ 1e-5 (fixing the 4-obs union-bound bug!). Documents why induction over small
  wiring spaces is trivially solved by brute force, whereas deduction from descriptions requires Romeo.
  """
  rng = np.random.default_rng(seed)
  t0 = time.perf_counter()

  # Enumerate all Depth-2 chain wirings over K=4 slots: (x_i op1 x_j) op2 x_k
  # Canonicalize commutative op1 (ADD/MUL) with i <= j -> 1,152 unique candidates
  cands: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []
  for op1 in (OP_ADD, OP_SUB, OP_MUL):
    for i in range(4):
      for j in range(4):
        if op1 in (OP_ADD, OP_MUL) and j < i:
          continue
        for op2 in (OP_ADD, OP_SUB, OP_MUL):
          for k in range(4):
            cands.append(((op1, i, j), (op2, 6, k)))

  probe_64 = rng.integers(0, p, size=(64, 6), dtype=np.int32)
  exact_hits = 0
  false_accepts = 0
  total_checked = 0

  for _ in range(n_problems):
    gold_idx = int(rng.integers(0, len(cands)))
    gold = cands[gold_idx]
    # M_obs = 6 strictly NONZERO observations in {1..P-1}
    obs_x = np.zeros((m_obs, 6), dtype=np.int32)
    obs_x[:, :4] = rng.integers(1, p, size=(m_obs, 4), dtype=np.int32)
    obs_y = oracle_execute_wiring(obs_x, gold, p=p)
    gold_probe = oracle_execute_wiring(probe_64, gold, p=p)

    found = None
    for cand in cands:
      total_checked += 1
      cy = oracle_execute_wiring(obs_x, cand, p=p)
      if np.array_equal(cy, obs_y):
        found = cand
        break

    if found is not None:
      cand_probe = oracle_execute_wiring(probe_64, found, p=p)
      if np.array_equal(cand_probe, gold_probe):
        exact_hits += 1
      else:
        false_accepts += 1

  dt = time.perf_counter() - t0
  return {
    "n_problems": n_problems,
    "n_candidates": len(cands),
    "m_obs_nonzero": m_obs,
    "func_equiv_acc": round(exact_hits / float(n_problems), 4),
    "false_accepts": false_accepts,
    "ms_per_problem": round(dt * 1000.0 / float(n_problems), 2),
  }

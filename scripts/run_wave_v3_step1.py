"""Mycelium Wave V3 Step 1 Falsification Benchmark (docs/V3_STEP1_PREREG.md).

Tests the shared wave-in / wave-out value interface, generic Householder O(22) operators
(zero per-operator structural bias), zero-label Algebraic-Grammar Nursery Loss, and
Snap-Per-Hop (Juliet projective measurement) across 3 arms x 2 seeds on Z_23:
  - Arm A1 (V3-Wave):      HouseholderTransformTree + 70% 1-hop CE + Zero-Label Nursery Loss
  - Arm A2 (V3-NoNursery): HouseholderTransformTree + 70% 1-hop CE only (nursery_wt = 0)
  - Arm A3 (V3-MLP):       Parameter-matched residual MLP + 70% 1-hop CE + same Nursery Loss

Run on R9700:
    DEV=PCI+AMD PYTHONPATH=. .venv/bin/python -u scripts/run_wave_v3_step1.py
"""
from __future__ import annotations
import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple
import numpy as np
from tinygrad import Tensor, Device, TinyJit, dtypes
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters

from mycelium.wave_v3 import (
  ConceptSimplex,
  OperatorSpec,
  HouseholderTransformTree,
  MatchedMLPTransformTree,
  compute_nursery_loss,
)


def build_atomic_split(spec: OperatorSpec, train_frac: float = 0.70, seed: int = 2026) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Build strict per-operator 70%/30% split of all (N_OPS, P) 1-hop atomic transitions.

  For P=23, train_frac=0.70 -> 16 train inputs (< rank 22!) and 7 strictly held-out inputs per op.
  Returns:
    y_targets:  (N_OPS, P) int32 ground-truth outputs
    train_mask: (N_OPS, P) float32 binary mask (1 = train, 0 = held-out)
    val_mask:   (N_OPS, P) float32 binary mask (1 = held-out, 0 = train)
  """
  rng = np.random.default_rng(seed)
  n_tr = int(round(spec.p * train_frac))  # 16 for P=23
  y_targets = np.zeros((spec.n_ops, spec.p), dtype=np.int32)
  train_mask = np.zeros((spec.n_ops, spec.p), dtype=np.float32)
  for op in range(spec.n_ops):
    for x in range(spec.p):
      y_targets[op, x] = spec.apply_oracle(op, x)
    perm = rng.permutation(spec.p)
    train_mask[op, perm[:n_tr]] = 1.0
  val_mask = 1.0 - train_mask
  assert int(train_mask.sum()) == spec.n_ops * n_tr
  assert int((train_mask * val_mask).sum()) == 0
  return y_targets, train_mask, val_mask


def build_eval_suites(spec: OperatorSpec, n_eval: int = 2000, seed: int = 9999) -> Dict[str, Tuple[np.ndarray, List[List[int]], np.ndarray]]:
  """Build frozen multi-hop composition suites (ZERO overlap with 1-hop training)."""
  rng = np.random.default_rng(seed)
  p = spec.p
  suites: Dict[str, Tuple[np.ndarray, List[List[int]], np.ndarray]] = {}

  def _oracle_chain(x0: int, ops: List[int]) -> int:
    cur = x0
    for op in ops:
      cur = spec.apply_oracle(op, cur)
    return cur

  # B2: ax + b (mod P) [Depth 2: mul(a) -> add(b)]
  xs, seqs, ys = [], [], []
  for _ in range(n_eval):
    x = int(rng.integers(0, p))
    a = int(rng.integers(1, p))
    b = int(rng.integers(0, p))
    ops = [spec.mul_id(a), spec.add_id(b)]
    xs.append(x); seqs.append(ops); ys.append((a * x + b) % p)
  suites["B2_mod_affine_ax_plus_b"] = (np.array(xs, np.int32), seqs, np.array(ys, np.int32))

  # B3: a(x + b) (mod P) [Depth 2: add(b) -> mul(a), filtered where a(x+b) != ax+b to prove non-commutativity!]
  xs, seqs, ys = [], [], []
  while len(xs) < n_eval:
    x = int(rng.integers(0, p))
    a = int(rng.integers(2, p))  # a != 1
    b = int(rng.integers(1, p))  # b != 0 -> guarantees a(x+b) != ax+b mod P!
    y_noncomm = (a * (x + b)) % p
    assert y_noncomm != (a * x + b) % p
    ops = [spec.add_id(b), spec.mul_id(a)]
    xs.append(x); seqs.append(ops); ys.append(y_noncomm)
  suites["B3_noncomm_a_x_plus_b"] = (np.array(xs, np.int32), seqs, np.array(ys, np.int32))

  # B4: a^{-1}(c - b) (mod P) [Depth 2: add(P-b) -> inv_mul(a), solving a*x + b = c]
  xs, seqs, ys = [], [], []
  for _ in range(n_eval):
    c = int(rng.integers(0, p))
    a = int(rng.integers(1, p))
    b = int(rng.integers(0, p))
    ops = [spec.add_id((-b) % p), spec.inv_mul_id(a)]
    y = (pow(a, -1, p) * (c - b)) % p
    assert (a * y + b) % p == c
    xs.append(c); seqs.append(ops); ys.append(y)
  suites["B4_lin_inv_ainv_c_minus_b"] = (np.array(xs, np.int32), seqs, np.array(ys, np.int32))

  # B5: a(bx + c) + d (mod P) [Depth 4: mul(b) -> add(c) -> mul(a) -> add(d)] (WAVE_V3_BLUEPRINT §6 headline!)
  xs, seqs, ys = [], [], []
  for _ in range(n_eval):
    x = int(rng.integers(0, p))
    a = int(rng.integers(1, p))
    b = int(rng.integers(1, p))
    c = int(rng.integers(0, p))
    d = int(rng.integers(0, p))
    ops = [spec.mul_id(b), spec.add_id(c), spec.mul_id(a), spec.add_id(d)]
    y = (a * (b * x + c) + d) % p
    assert y == _oracle_chain(x, ops)
    xs.append(x); seqs.append(ops); ys.append(y)
  suites["B5_depth4_a_bx_plus_c_plus_d"] = (np.array(xs, np.int32), seqs, np.array(ys, np.int32))

  # B6: Extreme depth random chains (Depth 8, Depth 16, Depth 32) over all 68 ops
  for depth in (8, 16, 32):
    xs, seqs, ys = [], [], []
    for _ in range(n_eval):
      x = int(rng.integers(0, p))
      ops = [int(rng.integers(0, spec.n_ops)) for _ in range(depth)]
      xs.append(x); seqs.append(ops); ys.append(_oracle_chain(x, ops))
    suites[f"B6_depth{depth}_random_chain"] = (np.array(xs, np.int32), seqs, np.array(ys, np.int32))

  # B7: Exact inverse consistency (T_inv(a) T_mul(a)(x) = x and R_neg^2(x) = x) over ALL (a, x) and x
  xs, seqs, ys = [], [], []
  for a in range(1, p):
    for x in range(p):
      xs.append(x); seqs.append([spec.mul_id(a), spec.inv_mul_id(a)]); ys.append(x)
      xs.append(x); seqs.append([spec.inv_mul_id(a), spec.mul_id(a)]); ys.append(x)
  for x in range(p):
    xs.append(x); seqs.append([spec.neg_id, spec.neg_id]); ys.append(x)
  suites["B7_inverse_consistency"] = (np.array(xs, np.int32), seqs, np.array(ys, np.int32))

  return suites


def eval_frozen_suite(
  model: HouseholderTransformTree | MatchedMLPTransformTree,
  simplex: ConceptSimplex,
  xs: np.ndarray,
  seqs: List[List[int]],
  ys: np.ndarray,
  snap_mode: str = "hard",
  noise_std: float = 0.0,
  beta: float = 12.0,
  noise_seed: int = 1234,
  mats_np: np.ndarray | None = None,
  mlp_cache: Dict[str, np.ndarray] | None = None,
) -> float:
  """Evaluate a completely frozen transformation tree on a fixed-depth composition suite."""
  n = len(xs)
  depth = len(seqs[0])
  ops_arr = np.array(seqs, dtype=np.int32)  # (N, depth)
  v = simplex.phi_np[xs].copy()             # (N, D)
  rng = np.random.default_rng(noise_seed)

  for step in range(depth):
    step_ops = ops_arr[:, step]  # (N,)
    if mats_np is not None:
      # Vectorized batched matvec: v_next[i] = mats_np[step_ops[i]] @ v[i]
      m_step = mats_np[step_ops]  # (N, D, D)
      v = np.einsum("nij,nj->ni", m_step, v)
    else:
      assert mlp_cache is not None and isinstance(model, MatchedMLPTransformTree)
      embs = mlp_cache["op_emb"][step_ops]  # (N, E)
      x_in = np.concatenate([v, embs], axis=-1)
      z = x_in @ mlp_cache["w1"] + mlp_cache["b1"]
      h = z / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
      v = v + (h @ mlp_cache["w2"] + mlp_cache["b2"])

    if noise_std > 0.0:
      v = v + rng.normal(0.0, noise_std, size=v.shape).astype(np.float32)

    if snap_mode == "hard":
      v, _ = simplex.hard_snap_np(v)
    elif snap_mode == "soft":
      v, _ = simplex.soft_snap_np(v, beta=beta)
    elif snap_mode == "unsnapped":
      pass
    else:
      raise ValueError(f"Unknown snap_mode: {snap_mode}")

  preds = simplex.unsnapped_decode_np(v)
  return float((preds == ys).mean())


def train_and_eval_arm(
  arm_name: str,
  model_kind: str,
  nursery_wt: float,
  spec: OperatorSpec,
  simplex: ConceptSimplex,
  suites: Dict[str, Tuple[np.ndarray, List[List[int]], np.ndarray]],
  steps: int = 6000,
  lr: float = 1e-2,
  beta: float = 12.0,
  seed: int = 2026,
) -> Dict[str, object]:
  """Train one arm strictly on 70% 1-hop atoms (+ optional zero-label Nursery Loss), freeze, and evaluate."""
  Tensor.manual_seed(seed)
  y_targets, train_mask_np, val_mask_np = build_atomic_split(spec, train_frac=0.70, seed=seed)

  if model_kind == "householder":
    model: HouseholderTransformTree | MatchedMLPTransformTree = HouseholderTransformTree(spec)
  elif model_kind == "mlp":
    model = MatchedMLPTransformTree(spec, op_emb_dim=32, hidden_dim=400)
  else:
    raise ValueError(f"Unknown model_kind: {model_kind}")

  params = get_parameters(model)
  Tensor.realize(*params)
  n_params = model.count_parameters()
  opt = Adam(params, lr=lr)

  # Pre-realize one-hot targets & train mask (zero Tensor.gather!)
  y_oh_np = np.zeros((spec.n_ops, spec.p, spec.p), dtype=np.float32)
  for op in range(spec.n_ops):
    for x in range(spec.p):
      y_oh_np[op, x, y_targets[op, x]] = 1.0
  y_oh_t = Tensor(y_oh_np, requires_grad=False).realize()
  tr_mask_t = Tensor(train_mask_np, requires_grad=False).realize()
  tr_denom = float(train_mask_np.sum())

  n_comm_pairs = 32
  rng_pair = np.random.default_rng(seed + 101)

  @TinyJit
  def train_step(pa_oh: Tensor, pm_oh: Tensor):
    with Tensor.train():
      opt.zero_grad()
      if isinstance(model, HouseholderTransformTree):
        out_all, mats = model.apply_all_to_centroids(simplex, hard_parity=False)
      else:
        out_all = model.apply_all_to_centroids(simplex)
        mats = None
      logits = simplex.logits(out_all, beta=beta)  # (N_OPS, P, P)
      nll = -(logits.log_softmax(axis=-1) * y_oh_t).sum(axis=-1)  # (N_OPS, P)
      ce_loss = (nll * tr_mask_t).sum() / tr_denom

      if nursery_wt > 0.0:
        nur_loss, _ = compute_nursery_loss(model, simplex, out_all, mats, pa_oh, pm_oh, beta=beta)
        total = ce_loss + nursery_wt * nur_loss
      else:
        nur_loss = Tensor(0.0, device=ce_loss.device, dtype=dtypes.float32)
        if isinstance(model, HouseholderTransformTree):
          total = ce_loss + 0.25 * model.parity_unitarity_loss()
        else:
          total = ce_loss

      total.backward()
      opt.step()
      Tensor.realize(total, ce_loss, nur_loss)
      return total, ce_loss, nur_loss

  def _sample_comm_pairs() -> Tuple[np.ndarray, np.ndarray]:
    pa = np.zeros((n_comm_pairs, 2, spec.n_ops), dtype=np.float32)
    pm = np.zeros((n_comm_pairs, 2, spec.n_ops), dtype=np.float32)
    a1 = rng_pair.integers(0, spec.p, size=n_comm_pairs)
    a2 = rng_pair.integers(0, spec.p, size=n_comm_pairs)
    m1 = rng_pair.integers(1, spec.p, size=n_comm_pairs)
    m2 = rng_pair.integers(1, spec.p, size=n_comm_pairs)
    idx = np.arange(n_comm_pairs)
    pa[idx, 0, a1] = 1.0
    pa[idx, 1, a2] = 1.0
    pm[idx, 0, spec.p + (m1 - 1)] = 1.0
    pm[idx, 1, spec.p + (m2 - 1)] = 1.0
    return pa, pm

  t0 = time.perf_counter()
  last_ce, last_nur = 0.0, 0.0
  for step in range(1, steps + 1):
    # Cosine LR schedule
    cur_lr = lr * 0.05 + 0.5 * (lr - lr * 0.05) * (1.0 + math.cos(math.pi * step / steps))
    opt.lr.assign(Tensor([cur_lr], dtype=dtypes.float32)).realize()
    pa_np, pm_np = _sample_comm_pairs()
    tot_t, ce_t, nur_t = train_step(Tensor(pa_np), Tensor(pm_np))
    if step in (1, 1500, 3000, 4500, steps):
      last_ce = float(ce_t.item())
      last_nur = float(nur_t.item())
      if step == steps:
        print(f"  [{arm_name:14s} seed={seed}] step {step:4d}/{steps} ({time.perf_counter()-t0:5.1f}s) | ce={last_ce:.4f} nur={last_nur:.4f}")

  Device[Device.DEFAULT].synchronize()
  train_time = time.perf_counter() - t0

  # Freeze model & materialize for exact frozen-tree evaluation
  if isinstance(model, HouseholderTransformTree):
    mats_np = model.all_matrices(hard_parity=True).numpy()  # (N_OPS, D, D)
    mlp_cache = None
    out_np = np.einsum("oij,pj->opi", mats_np, simplex.phi_np)  # (N_OPS, P, D)
    orth_err = model.max_unitarity_error()
    dets = [float(np.linalg.det(mats_np[i])) for i in range(spec.n_ops)]
    parity_counts = {"det_pos": int(sum(1 for d in dets if d > 0)), "det_neg": int(sum(1 for d in dets if d < 0))}
  else:
    mats_np = None
    mlp_cache = model.export_np_cache()
    out_np = model.apply_all_to_centroids(simplex).numpy()
    orth_err = None
    parity_counts = None

  # B1: Atomic 1-hop train vs strictly held-out 30% accuracy
  atomic_preds = simplex.unsnapped_decode_np(out_np)  # (N_OPS, P)
  atomic_correct = (atomic_preds == y_targets).astype(np.float32)
  b1_train = float((atomic_correct * train_mask_np).sum() / train_mask_np.sum())
  b1_heldout = float((atomic_correct * val_mask_np).sum() / val_mask_np.sum())

  # Per-family held-out atomic accuracy (add / mul / inv_mul / neg)
  p = spec.p
  b1_by_family = {
    "add": round(float((atomic_correct[:p] * val_mask_np[:p]).sum() / val_mask_np[:p].sum()), 4),
    "mul": round(float((atomic_correct[p:2*p-1] * val_mask_np[p:2*p-1]).sum() / val_mask_np[p:2*p-1].sum()), 4),
    "inv_mul": round(float((atomic_correct[2*p-1:3*p-2] * val_mask_np[2*p-1:3*p-2]).sum() / val_mask_np[2*p-1:3*p-2].sum()), 4),
    "neg": round(float((atomic_correct[spec.neg_id] * val_mask_np[spec.neg_id]).sum() / val_mask_np[spec.neg_id].sum()), 4),
  }

  # Evaluate all frozen multi-hop composition suites across all 3 snap modes (clean sigma=0)
  suite_results: Dict[str, Dict[str, float]] = {}
  for s_name, (xs, seqs, ys) in suites.items():
    suite_results[s_name] = {}
    for sm in ("hard", "soft", "unsnapped"):
      acc = eval_frozen_suite(model, simplex, xs, seqs, ys, snap_mode=sm, noise_std=0.0, beta=beta, mats_np=mats_np, mlp_cache=mlp_cache)
      suite_results[s_name][sm] = round(acc, 4)

  # Snap-Per-Hop (Juliet Ratchet) noise-resilience sweep at Depth 4, 16, 32
  noise_sweep: Dict[str, Dict[str, Dict[str, float]]] = {}
  for s_key in ("B5_depth4_a_bx_plus_c_plus_d", "B6_depth16_random_chain", "B6_depth32_random_chain"):
    xs, seqs, ys = suites[s_key]
    noise_sweep[s_key] = {}
    for sig in (0.0, 0.05, 0.10, 0.15):
      sig_k = f"sigma_{sig:.2f}"
      noise_sweep[s_key][sig_k] = {}
      for sm in ("hard", "soft", "unsnapped"):
        acc = eval_frozen_suite(model, simplex, xs, seqs, ys, snap_mode=sm, noise_std=sig, beta=beta, mats_np=mats_np, mlp_cache=mlp_cache)
        noise_sweep[s_key][sig_k][sm] = round(acc, 4)

  res = {
    "arm": arm_name,
    "model_kind": model_kind,
    "seed": seed,
    "params": n_params,
    "nursery_wt": nursery_wt,
    "train_time_s": round(train_time, 2),
    "final_ce": round(last_ce, 5),
    "final_nursery": round(last_nur, 5),
    "max_unitarity_err": round(orth_err, 7) if orth_err is not None else None,
    "parity_counts": parity_counts,
    "B1_atomic_train": round(b1_train, 4),
    "B1_atomic_heldout": round(b1_heldout, 4),
    "B1_by_family": b1_by_family,
    "suites": suite_results,
    "noise_sweep": noise_sweep,
  }
  print(
    f"    -> B1_heldout={b1_heldout*100:5.1f}% {b1_by_family} | "
    f"B2(ax+b)={suite_results['B2_mod_affine_ax_plus_b']['hard']*100:5.1f}% | "
    f"B3(a(x+b))={suite_results['B3_noncomm_a_x_plus_b']['hard']*100:5.1f}% | "
    f"B4(inv)={suite_results['B4_lin_inv_ainv_c_minus_b']['hard']*100:5.1f}% | "
    f"B5(d4)={suite_results['B5_depth4_a_bx_plus_c_plus_d']['hard']*100:5.1f}% | "
    f"B6(d16/d32)={suite_results['B6_depth16_random_chain']['hard']*100:5.1f}%/{suite_results['B6_depth32_random_chain']['hard']*100:5.1f}% | "
    f"B7(inv_con)={suite_results['B7_inverse_consistency']['hard']*100:5.1f}% | "
    f"S1(d32,sig=0.10 hard/unsnap)={noise_sweep['B6_depth32_random_chain']['sigma_0.10']['hard']*100:5.1f}%/{noise_sweep['B6_depth32_random_chain']['sigma_0.10']['unsnapped']*100:5.1f}%"
  )
  return res


def main():
  parser = argparse.ArgumentParser(description="Wave V3 Step 1 Falsification Benchmark")
  parser.add_argument("--p", type=int, default=23, help="Prime modulus P (default 23)")
  parser.add_argument("--steps", type=int, default=6000, help="Training steps per arm")
  parser.add_argument("--lr", type=float, default=1e-2, help="Peak Adam LR")
  parser.add_argument("--nursery-wt", type=float, default=0.5, help="Zero-label Nursery Loss weight")
  parser.add_argument("--beta", type=float, default=12.0, help="Simplex cosine temperature")
  parser.add_argument("--n-eval", type=int, default=2000, help="Frozen eval samples per suite")
  parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027], help="Seeds to run (twinned)")
  parser.add_argument("--arm", type=str, choices=("all", "A1_V3_Wave", "A2_NoNursery", "A3_V3_MLP"), default="all", help="Run a single arm (clean OS process) or all")
  parser.add_argument("--out", type=str, default="results/wave_v3_step1.json", help="Output JSON path")
  args = parser.parse_args()

  dev = Device[Device.DEFAULT]
  print(f"=== Mycelium Wave V3 Step 1 Falsification ({args.arm}) | P={args.p} | Device={Device.DEFAULT} ({getattr(dev, 'arch', 'cpu')}) ===")
  spec = OperatorSpec(p=args.p)
  simplex = ConceptSimplex(p=args.p)
  suites = build_eval_suites(spec, n_eval=args.n_eval, seed=9999)

  all_arms = [
    ("A1_V3_Wave", "householder", args.nursery_wt),
    ("A2_NoNursery", "householder", 0.0),
    ("A3_V3_MLP", "mlp", args.nursery_wt),
  ]
  arms = all_arms if args.arm == "all" else [a for a in all_arms if a[0] == args.arm]

  all_results: List[Dict[str, object]] = []
  for seed in args.seeds:
    print(f"\n--- Seed {seed} ---")
    for arm_name, kind, n_wt in arms:
      res = train_and_eval_arm(
        arm_name=arm_name,
        model_kind=kind,
        nursery_wt=n_wt,
        spec=spec,
        simplex=simplex,
        suites=suites,
        steps=args.steps,
        lr=args.lr,
        beta=args.beta,
        seed=seed,
      )
      all_results.append(res)

  os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
  with open(args.out, "w") as f:
    json.dump({"config": vars(args), "device": f"{Device.DEFAULT} ({getattr(dev, 'arch', 'cpu')})", "results": all_results}, f, indent=2)
  print(f"\nSaved full Wave V3 Step 1 report to {args.out}")


if __name__ == "__main__":
  main()

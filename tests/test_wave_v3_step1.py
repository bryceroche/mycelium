"""Contract & physics unit tests for Wave V3 Step 1 (Shared Value Interface + Householder O(D) + Nursery Loss).

Run on R9700:
    DEV=PCI+AMD PYTHONPATH=. .venv/bin/python tests/test_wave_v3_step1.py
"""
from __future__ import annotations
import time
import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave_v3 import (
  ConceptSimplex,
  OperatorSpec,
  HouseholderTransformTree,
  MatchedMLPTransformTree,
  compute_nursery_loss,
)


def test_concept_simplex_geometry():
  simplex = ConceptSimplex(p=23)
  gram = simplex.phi_np @ simplex.phi_np.T  # (23, 23)
  diag_err = float(np.abs(np.diag(gram) - 1.0).max())
  off_mask = ~np.eye(23, dtype=bool)
  expected_off = -1.0 / 22.0
  off_err = float(np.abs(gram[off_mask] - expected_off).max())
  assert diag_err < 1e-5, f"Non-unit centroid norms: {diag_err}"
  assert off_err < 1e-5, f"Simplex off-diagonal error: {off_err}"
  # Verify hard_snap recovers exact identity
  snapped, idx = simplex.hard_snap_np(simplex.phi_np)
  assert np.array_equal(idx, np.arange(23))
  assert np.allclose(snapped, simplex.phi_np, atol=1e-6)
  return f"P=23, D={simplex.dim}, diag_err={diag_err:.1e}, off_err={off_err:.1e}"


def test_householder_unitarity_and_both_parities():
  Tensor.manual_seed(11)
  spec = OperatorSpec(p=23)
  tree = HouseholderTransformTree(spec)
  mlp = MatchedMLPTransformTree(spec, op_emb_dim=32, hidden_dim=400)
  wp, mp = tree.count_parameters(), mlp.count_parameters()
  diff_pct = abs(wp - mp) / float(wp) * 100.0
  assert diff_pct < 0.5, f"Param parity mismatch: wave={wp}, mlp={mp} ({diff_pct:.2f}%)"

  # Exact orthogonality across all 68 operators
  u_err = tree.max_unitarity_error()
  assert u_err < 1e-4, f"Householder unitarity error too high: {u_err}"

  # Verify BOTH det = +1 and det = -1 are cleanly represented by parity_alpha
  mats_np = tree.all_matrices(hard_parity=True).numpy()
  dets = np.array([float(np.linalg.det(mats_np[i])) for i in range(spec.n_ops)])
  assert np.allclose(np.abs(dets), 1.0, atol=1e-4), f"Non-unit determinants: {dets[:5]}"
  assert (dets > 0.5).any() and (dets < -0.5).any(), "Expected both det=+1 and det=-1 at random init!"
  return f"wave={wp:,}, mlp={mp:,} (diff={diff_pct:.2f}%), max_orth_err={u_err:.2e}, det+={(dets>0).sum()}/det-={(dets<0).sum()}"


def test_zero_label_nursery_gradients_both_models():
  spec = OperatorSpec(p=23)
  simplex = ConceptSimplex(p=23)
  rng = np.random.default_rng(7)
  n_pairs = 16
  pa = np.zeros((n_pairs, 2, spec.n_ops), dtype=np.float32)
  pm = np.zeros((n_pairs, 2, spec.n_ops), dtype=np.float32)
  for i in range(n_pairs):
    pa[i, 0, int(rng.integers(0, spec.p))] = 1.0
    pa[i, 1, int(rng.integers(0, spec.p))] = 1.0
    pm[i, 0, spec.mul_id(int(rng.integers(1, spec.p)))] = 1.0
    pm[i, 1, spec.mul_id(int(rng.integers(1, spec.p)))] = 1.0
  t_pa = Tensor(pa)
  t_pm = Tensor(pm)

  # HouseholderTransformTree
  Tensor.manual_seed(22)
  tree = HouseholderTransformTree(spec)
  Tensor.realize(*get_parameters(tree))
  with Tensor.train():
    out_all, mats = tree.apply_all_to_centroids(simplex)
    loss_w, parts_w = compute_nursery_loss(tree, simplex, out_all, mats, t_pa, t_pm)
    loss_w.backward()
    gu = float(np.linalg.norm(tree.householder_u.grad.numpy()))
    ga = float(np.linalg.norm(tree.parity_alpha.grad.numpy()))
    assert np.isfinite(gu) and gu > 0.0 and np.isfinite(ga) and ga > 0.0

  # MatchedMLPTransformTree
  Tensor.manual_seed(22)
  mlp = MatchedMLPTransformTree(spec, op_emb_dim=32, hidden_dim=400)
  Tensor.realize(*get_parameters(mlp))
  with Tensor.train():
    out_m = mlp.apply_all_to_centroids(simplex)
    loss_m, parts_m = compute_nursery_loss(mlp, simplex, out_m, None, t_pa, t_pm)
    loss_m.backward()
    gm = float(np.linalg.norm(mlp.w1.grad.numpy()))
    assert np.isfinite(gm) and gm > 0.0

  Device[Device.DEFAULT].synchronize()
  return f"wave_nursery={float(loss_w.item()):.3f} (|gu|={gu:.2e},|ga|={ga:.2e}), mlp_nursery={float(loss_m.item()):.3f} (|gw1|={gm:.2e})"


def main():
  dev = Device[Device.DEFAULT]
  print(f"=== Wave V3 Step 1 Contract Tests | Device={Device.DEFAULT} ({getattr(dev, 'arch', 'cpu')}) ===")
  tests = [
    ("test_concept_simplex_geometry", test_concept_simplex_geometry),
    ("test_householder_unitarity_and_both_parities", test_householder_unitarity_and_both_parities),
    ("test_zero_label_nursery_gradients_both_models", test_zero_label_nursery_gradients_both_models),
  ]
  t0 = time.perf_counter()
  for name, fn in tests:
    ts = time.perf_counter()
    info = fn()
    print(f"[PASS] {name:46s} ({(time.perf_counter()-ts)*1000:6.1f} ms) | {info}")
  print(f"=== {len(tests)}/{len(tests)} PASSED in {time.perf_counter()-t0:.2f} s ===")


if __name__ == "__main__":
  main()

"""Contract & physics tests for Wave V3 Step 2 (docs/V3_STEP2_PREREG.md).

Run on R9700 via:
  JIT=2 DEV=PCI+AMD .venv/bin/pytest tests/test_wave_v3_step2.py -q
"""
from __future__ import annotations
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters

from mycelium.wave_v3.value_space import ConceptSimplex
from mycelium.wave_v3.operators import OperatorSpec
from mycelium.wave_v3.bus import (
  OP_ADD,
  OP_SUB,
  OP_MUL,
  OP_NOP,
  FrozenStep1Executor,
  oracle_execute_wiring,
  run_e1_engineering_checks,
  run_induction_enumeration_ceiling,
)
from mycelium.wave_v3.deduction_data import (
  OOD3_HELD_OUT_TRIPLES,
  VOCAB,
  _slot_tuple_bucket,
  build_deduction_split,
  render_view,
)
from mycelium.wave_v3.romeo_juliet import (
  FlatAnswerBaseline,
  RomeoBinder,
  evaluate_flat_baseline,
  evaluate_romeo_juliet_panel,
)


def _exact_step1_mats(simplex: ConceptSimplex, spec: OperatorSpec) -> np.ndarray:
  mats = np.zeros((spec.n_ops, simplex.dim, simplex.dim), dtype=np.float32)
  phi = simplex.phi_np
  xs = np.arange(spec.p, dtype=np.int32)
  for op_id in range(spec.n_ops):
    ys = np.array([spec.apply_oracle(op_id, int(x)) for x in xs], dtype=np.int32)
    mats[op_id] = (float(simplex.dim) / float(spec.p)) * (phi[ys].T @ phi[xs])
  return mats


def test_e1_crowded_bus_and_factor_collision():
  simplex = ConceptSimplex(23)
  res = run_e1_engineering_checks(simplex, n_samples=500, seed=42)
  e1a = res["E1a_equal_width_crowded_bus"]
  # Crowded regime (22*6=132 > 64 and 22*8=176 > 64): QR/Welch strictly outperforms random Gaussian at equal width
  assert e1a["D64"]["K6"]["qr_welch_sig0.05"] > e1a["D64"]["K6"]["rand_gauss_sig0.05"] + 0.04
  assert e1a["D64"]["K8"]["qr_welch_sig0.05"] > e1a["D64"]["K8"]["rand_gauss_sig0.05"] + 0.05
  # Crowded D=128 at K=6 (132 > 128) & K=8 (176 > 128)
  assert e1a["D128"]["K6"]["qr_welch_sig0.05"] >= 0.999
  assert e1a["D128"]["K8"]["qr_welch_sig0.05"] >= 0.995

  # E1b: equal-width D_key=32 §4 factor-collision check under +-30 deg opposite drift
  e1b = res["E1b_equal_width_factor_collision"]
  assert e1b["disjoint_role_xor_clock_fp_rate"] == 0.0
  assert e1b["disjoint_role_xor_clock_tp_rate"] >= 0.99
  assert e1b["summed_phase_fp_rate"] == 1.0


def test_induction_ceiling_and_frozen_executor():
  ind = run_induction_enumeration_ceiling(n_problems=25, m_obs=6, p=23, seed=2026)
  assert ind["func_equiv_acc"] == 1.0
  assert ind["false_accepts"] == 0

  simplex = ConceptSimplex(23)
  spec = OperatorSpec(23)
  exe = FrozenStep1Executor(simplex, spec, _exact_step1_mats(simplex, spec), d_bus=128, n_input_slots=6)
  ds = build_deduction_split("val_id", n_samples=60, n_views=5, seed=123)
  probe = np.random.default_rng(7).integers(0, 23, size=(64, 6), dtype=np.int32)
  for i in range(len(ds)):
    steps = [(int(ds.gold_ops[i, m]), int(ds.gold_lhs[i, m]), int(ds.gold_rhs[i, m])) for m in range(3)]
    assert np.array_equal(exe.execute_wiring(probe, steps), oracle_execute_wiring(probe, steps))


def test_deduction_split_hygiene_and_passive_sub():
  tr = build_deduction_split("train", n_samples=1200, n_views=1, seed=2026)
  o1 = build_deduction_split("ood_1", n_samples=300, n_views=5, seed=2027)
  o2 = build_deduction_split("ood_2", n_samples=300, n_views=5, seed=2028)
  o3 = build_deduction_split("ood_3", n_samples=300, n_views=5, seed=2029)

  # Strict vocabulary coverage: every token in OOD-1 must appear in train
  tr_toks = set(np.unique(tr.tokens).tolist())
  o1_toks = set(np.unique(o1.tokens).tolist())
  assert o1_toks.issubset(tr_toks), f"OOD-1 tokens missing from train: {o1_toks - tr_toks}"

  # Strict OOD-3 operator triple exclusion
  for i in range(len(tr)):
    if tr.is_depth3[i]:
      assert tuple(int(x) for x in tr.gold_ops[i]) not in OOD3_HELD_OUT_TRIPLES
  for i in range(len(o3)):
    assert o3.is_depth3[i] == 1
    assert tuple(int(x) for x in o3.gold_ops[i]) in OOD3_HELD_OUT_TRIPLES

  # Strict OOD-2 slot tuple bucket separation
  def _extract_active_tuple(ds, i):
    if ds.is_depth3[i] == 0:
      s0, s1 = int(ds.gold_lhs[i, 0]), int(ds.gold_rhs[i, 0])
      s2 = int(ds.gold_rhs[i, 1]) if int(ds.gold_lhs[i, 1]) == 6 else int(ds.gold_lhs[i, 1])
      return (s0, s1, s2)
    if ds.is_fork[i] == 1:
      return (int(ds.gold_lhs[i, 0]), int(ds.gold_rhs[i, 0]), int(ds.gold_lhs[i, 1]), int(ds.gold_rhs[i, 1]))
    s0, s1 = int(ds.gold_lhs[i, 0]), int(ds.gold_rhs[i, 0])
    s2 = int(ds.gold_rhs[i, 1]) if int(ds.gold_lhs[i, 1]) == 6 else int(ds.gold_lhs[i, 1])
    s3 = int(ds.gold_rhs[i, 2]) if int(ds.gold_lhs[i, 2]) == 7 else int(ds.gold_lhs[i, 2])
    return (s0, s1, s2, s3)

  for i in range(len(tr)):
    assert _slot_tuple_bucket(_extract_active_tuple(tr, i)) < 7
  for i in range(len(o2)):
    assert _slot_tuple_bucket(_extract_active_tuple(o2, i)) >= 7

  # Passive SUB check: "subtract second from fifth" = (x4 - x1) % 23
  rng = np.random.default_rng(0)
  steps = [(OP_SUB, 4, 1), (OP_NOP, 0, 0), (OP_NOP, 0, 0)]
  txt = render_view(steps, is_fork_join=False, tpl_pool=[0], rng=rng, style_idx=0)
  assert "subtract second from fifth" in txt
  x = np.array([[0, 10, 0, 0, 3, 0]], dtype=np.int32)
  assert int(oracle_execute_wiring(x, steps, p=23)[0]) == (3 - 10) % 23


def test_romeo_baseline_parity_and_step_on_device():
  Tensor.manual_seed(2026)
  romeo = RomeoBinder()
  flat = FlatAnswerBaseline()
  p_r = romeo.param_count()
  p_f = flat.param_count()
  rel_diff = abs(p_r - p_f) / float(min(p_r, p_f))
  assert 115_000 <= p_r <= 135_000, f"Unexpected Romeo params: {p_r}"
  assert rel_diff < 0.02, f"Param parity breach: Romeo={p_r}, Flat={p_f}, diff={rel_diff:.4f}"

  # One forward/backward/step smoke test on active device (R9700 when DEV=PCI+AMD)
  ds = build_deduction_split("val_id", n_samples=16, n_views=5, seed=55)
  simplex = ConceptSimplex(23)
  spec = OperatorSpec(23)

  Tensor.training = True
  opt_r = Adam(get_parameters(romeo), lr=3e-3)
  opt_r.zero_grad()
  bt = Tensor(ds.tokens[:, 0], dtype=dtypes.int32)
  loss_r = romeo.compute_loss(
    bt,
    Tensor(ds.gold_ops, dtype=dtypes.int32),
    Tensor(ds.gold_lhs, dtype=dtypes.int32),
    Tensor(ds.gold_rhs, dtype=dtypes.int32),
  )
  loss_r.backward()
  opt_r.step()
  assert np.isfinite(float(loss_r.numpy()))

  opt_f = Adam(get_parameters(flat), lr=3e-3)
  opt_f.zero_grad()
  sw = Tensor(simplex.phi_np[ds.slot_vals], dtype=dtypes.float32)
  loss_f = flat.compute_loss(bt, sw, Tensor(ds.gold_y, dtype=dtypes.int32))
  loss_f.backward()
  opt_f.step()
  assert np.isfinite(float(loss_f.numpy()))

  # End-to-end Juliet panel & Flat evaluator check
  exe = FrozenStep1Executor(simplex, spec, _exact_step1_mats(simplex, spec), d_bus=128, n_input_slots=6)
  rep_r = evaluate_romeo_juliet_panel(romeo, ds, exe, batch_size=16)
  assert "S2_A" in rep_r and "S2_C_single_view" in rep_r
  rep_f = evaluate_flat_baseline(flat, ds, simplex.phi_np, batch_size=16)
  assert "val_exact_view0" in rep_f and "val_exact_5view_avg" in rep_f

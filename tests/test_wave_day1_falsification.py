"""Contract & smoke tests for Section 4 Day-1 Falsification modules on R9700.

Run on R9700:
    DEV=PCI+AMD PYTHONPATH=. .venv/bin/python tests/test_wave_day1_falsification.py
"""
from __future__ import annotations
import time
import numpy as np
from tinygrad import Tensor, Device, TinyJit, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave.arith_data import (
  TASK_MUL,
  MUL_2X2,
  MUL_3X1,
  MUL_1X3,
  MUL_3X3,
  N_COARSE_CLASSES,
  build_day1_splits,
  decode_answer_np,
  mul_oracle_carries,
)
from mycelium.wave.solver import WaveV23Solver
from mycelium.wave.baseline import LoopedTransformerBaseline, match_baseline_dims
from scripts.run_wave_day1_falsification import (
  measure_per_beat_gradients_wave,
  measure_per_beat_gradients_baseline,
  diagnose_wave_carry_physics,
)


def test_arith_data_contracts():
  # Verify carry oracle on 423 * 517 = 218691
  co, ci, mc = mul_oracle_carries(423, 517)
  # k=0: 3*7=21 -> d0=1, c=2
  # k=1: 2*7+3*1+2=19 -> d1=9, c=1
  # k=2: 4*7+2*1+3*5+1=46 -> d2=6, c=4
  # k=3: 4*1+2*5+4=18 -> d3=8, c=1
  # k=4: 4*5+1=21 -> d4=1, c=2
  # k=5: 2 -> d5=2, c=0
  assert co == [2, 1, 4, 1, 2, 0], f"Unexpected carry_out: {co}"
  assert ci == [0, 2, 1, 4, 1, 2], f"Unexpected carry_in: {ci}"
  assert mc == 5, f"Unexpected max_carry_chain: {mc}"

  splits = build_day1_splits(
    seed=7,
    n_mod_add_train=200, n_mod_add_val=50,
    n_mod_affine_train=200, n_mod_affine_val=50,
    n_linear_train=200, n_linear_val=50,
    n_mul_2x2_train=200, n_mul_2x2_val=50,
    n_mul_3x1_train=100, n_mul_3x1_val=30,
    n_mul_1x3_train=100, n_mul_1x3_val=30,
    n_mul_3x2_ood=50, n_mul_3x3_ood=50,
  )
  tr, va, o32, o33 = splits["train"], splits["val_id"], splits["mul_3x2_ood"], splits["mul_3x3_ood"]

  # 1. Exact little-endian decode round-trip on every split
  for name, ds in splits.items():
    dec = decode_answer_np(ds.y_sign, ds.y_digits)
    assert np.array_equal(dec, ds.answers), f"Decode mismatch on {name}"

  # 2. Mixed-length training includes 2x2, 3x1, 1x3 and NEVER includes 3x3
  tr_mul_subs = set(tr.subtype[tr.op_label == TASK_MUL].tolist())
  assert {MUL_2X2, MUL_3X1, MUL_1X3}.issubset(tr_mul_subs), f"Missing train mul subtypes: {tr_mul_subs}"
  assert MUL_3X3 not in tr_mul_subs, "3x3 leaked into train!"

  # 3. Strict zero overlap between train and val_id / OOD on x_global
  tr_rows = {row.tobytes() for row in tr.x_global}
  for name, ds in (("val_id", va), ("mul_3x2_ood", o32), ("mul_3x3_ood", o33)):
    overlap = sum(1 for row in ds.x_global if row.tobytes() in tr_rows)
    assert overlap == 0, f"Found {overlap} overlapping examples between train and {name}!"

  # 4. All 6 Band-0 Matryoshka coarse classes populated
  coarse_set = set(tr.y_coarse.tolist())
  assert len(coarse_set) == N_COARSE_CLASSES, f"Not all coarse classes populated: {coarse_set}"

  # 5. Shift-equivariance check: x_rel[k=2] on 1x3 (4 * 517) == x_rel[k=4] on 3x3 (423 * 517)
  from mycelium.wave.arith_data import _encode_records
  d_1x3 = _encode_records([(TASK_MUL, 4, 517, 0, 0, 4 * 517, MUL_1X3)])
  d_3x3 = _encode_records([(TASK_MUL, 423, 517, 0, 0, 423 * 517, MUL_3X3)])
  assert np.array_equal(d_1x3.x_rel[0, 2], d_3x3.x_rel[0, 4]), "Relative window not shift-equivariant!"
  return f"train={len(tr)}, val={len(va)}, zero_overlap=True, shift_equiv=True"


def test_parity_and_mzi_zero_wd():
  Tensor.manual_seed(11)
  wave = WaveV23Solver(band_dim=16, ffn_dim=128)
  wp = wave.count_parameters()
  d_model, d_ff = match_baseline_dims(wp, n_heads=4)
  base = LoopedTransformerBaseline(d_model=d_model, d_ff=d_ff, n_heads=4)
  bp = base.count_parameters()
  diff_pct = abs(wp - bp) / float(wp) * 100.0
  assert diff_pct < 1.5, f"Parameter parity diff too large: {diff_pct:.2f}% (wave={wp}, base={bp})"

  # Verify optimizer partition covers 100% of parameters with zero overlap and zero MZI WD
  opt_m, opt_a = wave.build_optimizers(muon_lr=1e-2, adam_lr=1e-3, weight_decay=0.5)
  covered = set()
  for cp in opt_m.params + opt_a.complex_params:
    assert id(cp.re) not in covered and id(cp.im) not in covered
    covered.add(id(cp.re))
    covered.add(id(cp.im))
  for rp in opt_a.real_params:
    assert id(rp) not in covered
    covered.add(id(rp))
  all_p = {id(p) for p in get_parameters(wave)}
  assert covered == all_p, f"Wave param partition mismatch: covered={len(covered)} vs all={len(all_p)}"

  # Verify zero WD drift on all MZI angles with zero grads
  mzi_snap = [p.numpy().copy() for p in wave.mzi_angle_params()]
  for p in wave.mzi_angle_params():
    p.grad = Tensor.zeros_like(p)
  opt_a.step()
  drift = max(float(np.abs(p.numpy() - s).max()) for p, s in zip(wave.mzi_angle_params(), mzi_snap))
  assert drift == 0.0, f"MZI angles suffered WD drift: {drift}"

  # Verify baseline optimizer covers 100% of parameters
  bm, ba = base.build_optimizers(muon_lr=1e-2, adam_lr=1e-3, weight_decay=0.01)
  b_cov = {id(p) for p in bm.params} | {id(p) for p in ba.real_params}
  b_all = {id(p) for p in get_parameters(base)}
  assert b_cov == b_all, f"Baseline param partition mismatch: covered={len(b_cov)} vs all={len(b_all)}"
  return f"wave={wp:,}, base={bp:,} (diff={diff_pct:.2f}%, d={d_model}, ff={d_ff}), mzi_wd_drift=0.0"


def test_tinyjit_train_and_telemetry_smoke():
  Tensor.manual_seed(22)
  splits = build_day1_splits(
    seed=22,
    n_mod_add_train=64, n_mod_add_val=32,
    n_mod_affine_train=64, n_mod_affine_val=32,
    n_linear_train=64, n_linear_val=32,
    n_mul_2x2_train=64, n_mul_2x2_val=32,
    n_mul_3x1_train=32, n_mul_3x1_val=16,
    n_mul_1x3_train=32, n_mul_1x3_val=16,
    n_mul_3x2_ood=32, n_mul_3x3_ood=32,
  )
  tr = splits["train"]
  bs = 32

  # Wave @TinyJit smoke
  wave = WaveV23Solver(band_dim=16, ffn_dim=128)
  Tensor.realize(*get_parameters(wave))
  wm, wa = wave.build_optimizers()

  @TinyJit
  def w_step(xg, xp, xr, yd, ys, yc, op):
    with Tensor.train():
      wm.zero_grad()
      wa.zero_grad()
      out = wave.forward(xg, xp, xr)
      loss, _ = wave.compute_loss(out, yd, ys, yc, op)
      loss.backward()
      grads = wm.grad_tensors() + wa.grad_tensors()
      Tensor.realize(loss, *grads)
      upd = wm.step(realize=False) + wa.step(realize=False)
      Tensor.realize(*upd)
      return loss

  w_losses = []
  for s in range(4):
    ts = time.perf_counter()
    sl = slice(s * bs, (s + 1) * bs)
    lv = float(w_step(
      Tensor(tr.x_global[sl]), Tensor(tr.x_premises[sl]), Tensor(tr.x_rel[sl]),
      Tensor(tr.y_digits[sl]), Tensor(tr.y_sign[sl]), Tensor(tr.y_coarse[sl]), Tensor(tr.op_label[sl])
    ).item())
    assert np.isfinite(lv), f"Non-finite Wave loss at step {s}: {lv}"
    w_losses.append(lv)
    print(f"    wave step {s}: {time.perf_counter()-ts:.2f}s | loss={lv:.4f}", flush=True)

  wg = measure_per_beat_gradients_wave(wave, splits["val_id"], batch_size=32)
  assert len(wg["beat_grad_norms"]) == 24
  assert wg["grad_ratio_b0_b5"] >= 1e-2, f"Wave grad ratio too low: {wg['grad_ratio_b0_b5']}"
  wphys = diagnose_wave_carry_physics(wave, splits["mul_3x3_ood"], max_samples=32)
  assert max(wphys["mzi_unitarity_err"]) < 1e-4

  # Baseline @TinyJit smoke
  d_model, d_ff = match_baseline_dims(wave.count_parameters(), n_heads=4)
  base = LoopedTransformerBaseline(d_model=d_model, d_ff=d_ff, n_heads=4)
  Tensor.realize(*get_parameters(base))
  bm, ba = base.build_optimizers()

  @TinyJit
  def b_step(xg, xp, xr, yd, ys):
    with Tensor.train():
      bm.zero_grad()
      ba.zero_grad()
      out = base.forward(xg, xp, xr)
      loss, _ = base.compute_loss(out, yd, ys)
      loss.backward()
      grads = bm.grad_tensors() + ba.grad_tensors()
      Tensor.realize(loss, *grads)
      upd = bm.step(realize=False) + ba.step(realize=False)
      Tensor.realize(*upd)
      return loss

  b_losses = []
  for s in range(4):
    ts = time.perf_counter()
    sl = slice(s * bs, (s + 1) * bs)
    lv = float(b_step(
      Tensor(tr.x_global[sl]), Tensor(tr.x_premises[sl]), Tensor(tr.x_rel[sl]),
      Tensor(tr.y_digits[sl]), Tensor(tr.y_sign[sl])
    ).item())
    assert np.isfinite(lv), f"Non-finite Baseline loss at step {s}: {lv}"
    b_losses.append(lv)
    print(f"    base step {s}: {time.perf_counter()-ts:.2f}s | loss={lv:.4f}", flush=True)

  bg = measure_per_beat_gradients_baseline(base, splits["val_id"], batch_size=32)
  assert len(bg["beat_grad_norms"]) == 24
  return (
    f"wave_loss={w_losses[0]:.2f}->{w_losses[-1]:.2f} (g0/g5={wg['grad_ratio_b0_b5']:.3f}), "
    f"base_loss={b_losses[0]:.2f}->{b_losses[-1]:.2f} (g0/g5={bg['grad_ratio_b0_b5']:.3f})"
  )


def main():
  dev = Device[Device.DEFAULT]
  print(f"=== Section 4 Falsification Contract Tests | Device={Device.DEFAULT} ({getattr(dev, 'arch', 'cpu')}) ===")
  tests = [
    ("test_arith_data_contracts", test_arith_data_contracts),
    ("test_parity_and_mzi_zero_wd", test_parity_and_mzi_zero_wd),
    ("test_tinyjit_train_and_telemetry_smoke", test_tinyjit_train_and_telemetry_smoke),
  ]
  t_all = time.perf_counter()
  for name, fn in tests:
    t0 = time.perf_counter()
    info = fn()
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] {name:38s} ({dt:7.1f} ms) | {info}")
  print(f"=== {len(tests)}/{len(tests)} PASSED in {time.perf_counter() - t_all:.2f} s ===")


if __name__ == "__main__":
  main()

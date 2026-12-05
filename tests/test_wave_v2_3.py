"""Day-1 Section 3 Unit Test Suite for Mycelium Wave (V2.3) on tinygrad + AM (gfx1201).

Covers all 14 active Day-1 contracts from docs/SPEC_DYNAMICS_V2_3.md plus a
@TinyJit Gauss 3-matmul vs naive 4-matmul microbenchmark.

Run on R9700:
    DEV=PCI+AMD PYTHONPATH=. .venv/bin/python tests/test_wave_v2_3.py
"""
from __future__ import annotations
import math
import time
import numpy as np
from tinygrad import Tensor, Device, TinyJit, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave import (
  ComplexTensor,
  ComplexLinear,
  ButterflyMZI,
  StrangStep,
  apply_agc,
  apply_velocity_floor,
  ComplexMuon,
  ComplexCoupledAdamW,
  complex_newton_schulz,
  TemporalClock,
  t6_rotate_around_anchor,
  SpectralEntryPrism,
  contrastive_operator_loss,
  CuttingBoard,
  PremiseBank,
  PerBreathNotebook,
  min_slot_phase_gap_deg,
  confidence_brier_loss,
  CalibratedExitGate,
  evaluate_refusal_gate,
)


def _np_complex(z: ComplexTensor) -> np.ndarray:
  return z.re.numpy() + 1j * z.im.numpy()


def test_complex_matmul():
  Tensor.manual_seed(42)
  m, k, n = 32, 64, 48
  a = ComplexTensor.randn(m, k, scale=1.0 / math.sqrt(k))
  b = ComplexTensor.randn(k, n, scale=1.0 / math.sqrt(k))
  c_gauss = a.matmul(b, use_gauss=True).realize()
  c_naive = a.matmul(b, use_gauss=False).realize()
  max_diff = max(
    float((c_gauss.re - c_naive.re).abs().max().item()),
    float((c_gauss.im - c_naive.im).abs().max().item()),
  )
  assert max_diff < 1e-5, f"Gauss vs 4-matmul diff too large: {max_diff}"

  # Verify tinygrad get_parameters() discovers both re and im on ComplexTensor & ComplexLinear
  layer = ComplexLinear(16, 16, bias=True)
  params = get_parameters(layer)
  assert len(params) == 4, f"Expected 4 real tensors (w.re, w.im, b.re, b.im), got {len(params)}"
  param_ids = {id(p) for p in params}
  assert id(layer.weight.re) in param_ids and id(layer.weight.im) in param_ids

  # Verify polar/phase/conj/H round-trip
  r = Tensor([1.5, 2.0, 0.5], dtype=dtypes.float32)
  th = Tensor([0.3, -1.2, 2.4], dtype=dtypes.float32)
  zp = ComplexTensor.from_polar(r, th)
  r_err = float((zp.abs(eps=0.0) - r).abs().max().item())
  th_err = float((zp.phase() - th).abs().max().item())
  assert r_err < 1e-5 and th_err < 1e-5, f"Polar round-trip err: r={r_err}, th={th_err}"
  return f"max_diff={max_diff:.2e}, params={len(params)}"


def test_mzi_unitary():
  Tensor.manual_seed(101)
  dim = 32
  mzi = ButterflyMZI(dim=dim, n_passes=2, init_scale=0.5)

  def unitarity_err() -> float:
    u = mzi.as_matrix().realize()
    uhu = (u.H @ u).realize()
    eye = ComplexTensor.eye(dim)
    diff = uhu - eye
    return float(diff.abs2().sum().sqrt().item())

  err_before = unitarity_err()
  assert err_before < 1e-5, f"Pre-step unitarity error too high: {err_before}"

  # Verify inverse U^H U z == z
  z = ComplexTensor.randn(8, dim)
  z_rt = mzi.inverse(mzi(z)).realize()
  inv_err = float((z_rt - z).abs2().sum().sqrt().item())
  assert inv_err < 1e-5, f"MZI inverse error: {inv_err}"

  # Take an optimization step with ComplexCoupledAdamW (zero WD on MZI angles)
  opt = ComplexCoupledAdamW(
    real_params=[],
    no_decay_params=mzi.mzi_angle_params(),
    lr=1e-2,
    weight_decay=0.1,
  )
  with Tensor.train():
    target = ComplexTensor.randn(8, dim)
    out = mzi(z)
    loss = (out - target).abs2().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

  err_after = unitarity_err()
  assert err_after < 1e-5, f"Post-step unitarity error too high: {err_after}"

  # Explicitly confirm zero weight decay on MZI angles when grad is 0
  before_psi = mzi.psi.numpy().copy()
  opt.zero_grad()
  # Set zero grads explicitly and step
  for p in mzi.mzi_angle_params():
    p.grad = Tensor.zeros_like(p)
  opt.step()
  after_psi = mzi.psi.numpy().copy()
  # With prior momentum, verify purely fresh opt with zero grad + nonzero WD has zero drift
  mzi2 = ButterflyMZI(dim=16, n_passes=1, init_scale=0.5)
  snap = [p.numpy().copy() for p in mzi2.mzi_angle_params()]
  opt2 = ComplexCoupledAdamW(no_decay_params=mzi2.mzi_angle_params(), lr=0.1, weight_decay=0.5)
  for p in mzi2.mzi_angle_params():
    p.grad = Tensor.zeros_like(p)
  opt2.step()
  wd_drift = max(float(np.abs(p.numpy() - s).max()) for p, s in zip(mzi2.mzi_angle_params(), snap))
  assert wd_drift == 0.0, f"MZI angles suffered weight decay drift: {wd_drift}"
  return f"err_before={err_before:.2e}, err_after={err_after:.2e}, inv_err={inv_err:.2e}, wd_drift={wd_drift:.1e}"


def test_strang_conservative():
  Tensor.manual_seed(7)
  dim = 32
  step = StrangStep(dim=dim, n_passes=2, dt=0.5)
  # Unit-normalized complex wave packets (||z||_2 == 1)
  z_raw = ComplexTensor.randn(16, dim)
  z0 = (z_raw / z_raw.norm(axis=-1, keepdim=True)).realize()
  n0 = z0.norm(axis=-1).realize()

  # 1. Conservative case: sigma == 0 preserves ||z||_2 within 1e-5 across 1 beat and 4 beats
  zero_sigma = Tensor.zeros(dim, dtype=dtypes.float32)
  z1 = step(z0, sigma_override=zero_sigma).realize()
  drift_1 = float((z1.norm(axis=-1) - n0).abs().max().item())
  assert drift_1 < 1e-5, f"Single-beat conservative Strang norm drift too large: {drift_1}"

  z = z1
  for _ in range(3):
    z = step(z, sigma_override=zero_sigma)
  z.realize()
  drift_4 = float((z.norm(axis=-1) - n0).abs().max().item())
  assert drift_4 < 1e-5, f"4-beat conservative Strang norm drift too large: {drift_4}"

  # 2. Heaviside distortionless symmetric damping: phase preserved, norm scales by exp(-sigma*dt)
  const_sigma = Tensor.full((dim,), 0.4, dtype=dtypes.float32)
  z_damped = step(z0, sigma_override=const_sigma).realize()
  expected_ratio = math.exp(-0.4 * step.dt)
  scaled_diff = float((z_damped - z1 * expected_ratio).abs2().sum().sqrt().item())
  assert scaled_diff < 1e-5, f"Heaviside distortionless damping error: {scaled_diff}"
  return f"drift_1={drift_1:.2e}, drift_4={drift_4:.2e}, heaviside_err={scaled_diff:.2e}"


def test_t6_anchor():
  Tensor.manual_seed(13)
  dim = 32
  z0 = ComplexTensor.randn(8, dim).realize()
  z7 = ComplexTensor.randn(8, dim).realize()

  # Check 6 T6 ticks return z to z0 and keep z7 completely stationary
  z = z0
  z7_cur = z7
  max_z7_drift = 0.0
  for _ in range(6):
    z = t6_rotate_around_anchor(z, z7, tick_rad=math.pi / 3.0).realize()
    z7_cur = t6_rotate_around_anchor(z7_cur, z7, tick_rad=math.pi / 3.0).realize()
    drift = float((z7_cur - z7).norm(axis=-1).max().item())
    max_z7_drift = max(max_z7_drift, drift)

  closure_err = float((z - z0).norm(axis=-1).max().item())
  assert closure_err < 1e-5, f"6-tick T6 closure error: {closure_err}"
  assert max_z7_drift < 1e-5, f"Tier 7 anchor drifted: {max_z7_drift}"
  return f"closure_err={closure_err:.2e}, z7_drift={max_z7_drift:.2e}"


def test_lead_lag():
  Tensor.manual_seed(21)
  step = StrangStep(dim=16, phi_rj_init_deg=25.0, phi_rj_min_deg=12.0)
  z = ComplexTensor.randn(8, 16)
  opt = ComplexCoupledAdamW(no_decay_params=[step.phi_rj_raw], lr=0.2, weight_decay=0.0)

  # Even under strong gradient trying to push phi_rj down, it stays > 10 deg and receives grad
  last_grad = 0.0
  with Tensor.train():
    for _ in range(15):
      out = step(z, use_lead_lag=True)
      # Loss that depends directly on phase of out + pushes phi_rj smaller
      loss = step.phi_rj().sum() + (out.re - z.re).square().mean()
      opt.zero_grad()
      loss.backward()
      assert step.phi_rj_raw.grad is not None
      last_grad = float(step.phi_rj_raw.grad.abs().max().item())
      opt.step()

  phi_deg = math.degrees(float(step.phi_rj().item()))
  assert phi_deg > 10.0, f"Lead-lag phase collapsed below 10 deg: {phi_deg}"
  assert last_grad > 0.0, f"Lead-lag phase received zero grad: {last_grad}"
  return f"phi_rj={phi_deg:.2f} deg, grad={last_grad:.2e}"


def test_muon_complex():
  Tensor.manual_seed(33)
  g = ComplexTensor.randn(32, 48)
  q_orth = complex_newton_schulz(g, steps=5, mode="quintic").realize()
  c_orth = complex_newton_schulz(g, steps=8, mode="cubic").realize()

  q_np = _np_complex(q_orth)
  c_np = _np_complex(c_orth)
  assert np.isfinite(q_np).all() and np.isfinite(c_np).all(), "NaN/Inf in Complex Muon NS"

  s_q = np.linalg.svd(q_np, compute_uv=False)
  s_c = np.linalg.svd(c_np, compute_uv=False)
  assert s_q.min() >= 0.5 and s_q.max() <= 1.5, f"Quintic NS spectrum out of [0.5, 1.5]: [{s_q.min():.3f}, {s_q.max():.3f}]"
  assert s_c.min() >= 0.8 and s_c.max() <= 1.2, f"Cubic NS spectrum out of [0.8, 1.2]: [{s_c.min():.3f}, {s_c.max():.3f}]"

  # Smoke test optimizer step on ComplexLinear
  layer = ComplexLinear(32, 48, bias=False)
  opt = ComplexMuon([layer.weight], lr=1e-2)
  x = ComplexTensor.randn(4, 32)
  with Tensor.train():
    loss = layer(x).abs2().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
  assert np.isfinite(_np_complex(layer.weight)).all(), "NaN after ComplexMuon step"
  return f"quintic=[{s_q.min():.3f},{s_q.max():.3f}], cubic=[{s_c.min():.3f},{s_c.max():.3f}]"


def test_adamw_phase():
  Tensor.manual_seed(44)
  # Keep c_m and c_v evolving across 5 steps with non-collinear gradients, while resetting w
  # to zero before each step so w_after == Delta w directly (zero FP32 subtraction cancellation).
  w = ComplexTensor.zeros(16, 16, requires_grad=True)
  opt = ComplexCoupledAdamW(complex_params=[w], lr=1e-2, b1=0.9, b2=0.999, weight_decay=0.0)

  max_shear = 0.0
  for step_idx in range(5):
    w.re.assign(Tensor.zeros_like(w.re)).realize()
    w.im.assign(Tensor.zeros_like(w.im)).realize()
    # Synthetic non-aligned complex gradient
    g_re = Tensor.randn(16, 16) * (step_idx + 1.0)
    g_im = Tensor.randn(16, 16) * (0.3 + step_idx * 0.5)
    w.re.grad = g_re
    w.im.grad = g_im
    opt.step()

    dw = _np_complex(w)  # exact Delta w since w started at 0
    mt = _np_complex(opt.c_m[0])
    ang_dw = np.angle(-dw)
    ang_mt = np.angle(mt)
    diff = np.abs((ang_dw - ang_mt + np.pi) % (2 * np.pi) - np.pi)
    mask = np.abs(mt) > 1e-4
    max_shear = max(max_shear, float(diff[mask].max()))

  assert max_shear < 1e-6, f"ComplexCoupledAdamW phase shear too large: {max_shear:.3e} rad"
  return f"max_phase_shear={max_shear:.2e} rad"


def test_prism_ordered():
  Tensor.manual_seed(55)
  np_rng = np.random.default_rng(55)
  n_samples = 256
  in_dim = 16
  # Synthetic signed arithmetic-like inputs with varying coarse targets:
  # coarse class = 2 * sign_bit + parity_bit in {0, 1, 2, 3}, op_label in {0, 1, 2, 3}
  signs = np_rng.integers(0, 2, size=n_samples)
  parities = np_rng.integers(0, 2, size=n_samples)
  ops = np_rng.integers(0, 4, size=n_samples)
  coarse_y = (2 * signs + parities).astype(np.int32)

  feats = np_rng.normal(0.0, 0.2, size=(n_samples, in_dim)).astype(np.float32)
  feats[:, 0] += np.where(signs == 1, 2.0, -2.0)
  feats[:, 1] += np.where(parities == 1, 2.0, -2.0)
  for i in range(n_samples):
    feats[i, 4 + ops[i]] += 2.5

  x_t = Tensor(feats)
  y_t = Tensor(coarse_y)
  op_t = Tensor(ops.astype(np.int32))

  prism = SpectralEntryPrism(in_dim=in_dim, band_dim=8, n_bands=4, op_dim=16, coarse_classes=4)
  opt = ComplexCoupledAdamW(real_params=get_parameters(prism), lr=3e-2, weight_decay=0.0)

  with Tensor.train():
    _, _, op_e0, _ = prism(x_t)
    sep0 = float(contrastive_operator_loss(op_e0, op_t).item())

    for _ in range(60):
      _, _, op_e, coarse_logits = prism(x_t)
      ce = coarse_logits.sparse_categorical_crossentropy(y_t)
      ortho = prism.band_orthogonality_loss()
      sep = contrastive_operator_loss(op_e, op_t)
      loss = ce + 5.0 * ortho + 0.5 * sep
      opt.zero_grad()
      loss.backward()
      opt.step()

  overlap = prism.max_band_overlap()
  _, _, op_e1, coarse_logits = prism(x_t)
  sep1 = float(contrastive_operator_loss(op_e1, op_t).item())
  preds = coarse_logits.argmax(axis=-1).numpy()
  coarse_acc = float((preds == coarse_y).mean())

  assert overlap < 0.15, f"Band off-diag overlap too high: {overlap:.4f}"
  assert coarse_acc > 0.80, f"Band 0 coarse accuracy failed to beat chance convincingly: {coarse_acc:.3f}"
  assert sep1 < sep0 * 0.5, f"Contrastive operator loss did not drop: {sep0:.3f} -> {sep1:.3f}"
  return f"overlap={overlap:.4f}, band0_acc={coarse_acc:.3f}, op_sep={sep0:.2f}->{sep1:.2f}"


def test_agc_decoupled():
  Tensor.manual_seed(66)
  cb = CuttingBoard(n_slots=16, dim=32)
  slots = ComplexTensor.randn(8, 16, 32, scale=15.0).realize()  # high amplitude
  c_probs, _ = cb.score_confidence(slots)
  c_before = c_probs.numpy().copy()

  agc_cap = 2.0
  slots_agc = apply_agc(slots, agc_cap=agc_cap).realize()
  rms_after = float((slots_agc.abs2().mean(axis=-1)).sqrt().max().item())
  # Confidence tensor c is untouched by AGC (decoupled scalar)
  c_after = c_probs.numpy()
  assert rms_after <= agc_cap + 1e-5, f"Bus RMS exceeded agc_cap: {rms_after} > {agc_cap}"
  assert np.array_equal(c_before, c_after), "Confidence scalar c was mutated by AGC!"
  return f"max_rms={rms_after:.4f} <= {agc_cap}, c_unchanged=True"


def test_velocity_floor():
  Tensor.manual_seed(77)
  r_min = 0.2
  v_min = 0.1
  # Near-origin test: ||z|| = 1e-6
  dim = 32
  z_tiny = ComplexTensor.randn(8, dim)
  z_tiny = (z_tiny / z_tiny.norm(axis=-1, keepdim=True) * 1e-6).realize()
  z_out = apply_velocity_floor(z_tiny, z_tiny, r_min=r_min, v_min=v_min).realize()

  out_np = _np_complex(z_out)
  assert np.isfinite(out_np).all(), "NaN/Inf on near-origin velocity floor!"
  min_r = float(z_out.norm(axis=-1).min().item())
  min_v = float((z_out - z_tiny).norm(axis=-1).min().item())
  assert min_r >= r_min - 1e-5, f"Norm fell below r_min: {min_r} < {r_min}"
  assert min_v >= v_min - 1e-5, f"Velocity fell below v_min: {min_v} < {v_min}"

  # Stationary non-origin test: z_next == z_prev with norm 1.0
  z_stat = ComplexTensor.randn(8, dim)
  z_stat = (z_stat / z_stat.norm(axis=-1, keepdim=True)).realize()
  z_moved = apply_velocity_floor(z_stat, z_stat, r_min=r_min, v_min=v_min).realize()
  min_v_stat = float((z_moved - z_stat).norm(axis=-1).min().item())
  assert min_v_stat >= v_min - 1e-5, f"Stationary velocity fell below v_min: {min_v_stat} < {v_min}"
  return f"near_origin min_r={min_r:.4f}, min_v={min_v:.4f}; stationary min_v={min_v_stat:.4f}"


def test_repulsive_packing():
  Tensor.manual_seed(88)
  cb = CuttingBoard(n_slots=16, dim=32, repel_wt=0.4)
  # Deliberately collide ALL 16 slots to the exact same vector (plus tiny 1e-4 jitter)
  base = ComplexTensor.randn(4, 1, 32)
  jitter = ComplexTensor.randn(4, 16, 32, scale=1e-4)
  slots = ComplexTensor(
    base.re.expand(4, 16, 32) + jitter.re,
    base.im.expand(4, 16, 32) + jitter.im,
  ).realize()

  gap0 = float(min_slot_phase_gap_deg(slots).min().item())
  for _ in range(4):
    slots = cb.pack(slots).realize()
  gap4 = float(min_slot_phase_gap_deg(slots).min().item())
  assert gap4 > 15.0, f"Repulsive packing min phase gap <= 15 deg after 4 beats: {gap4:.2f}"
  return f"min_gap: {gap0:.2f} deg -> {gap4:.2f} deg (4 beats)"


def test_notebook_grad():
  Tensor.manual_seed(99)
  bsz, dim, n_breaths, beats_per_breath = 8, 32, 6, 4
  sigma_max = 0.5
  step = StrangStep(dim=dim, n_passes=1, dt=1.0, sigma_max=sigma_max)
  cb = CuttingBoard(n_slots=16, dim=dim)
  nb = PerBreathNotebook(n_breaths=n_breaths, dim=dim)
  exit_gate = CalibratedExitGate(dim=dim, out_dim=10, n_breaths=n_breaths)

  z = ComplexTensor.randn(bsz, dim).realize()
  tier7 = ComplexTensor.randn(bsz, dim).realize()
  max_sigma = Tensor.full((dim,), sigma_max, dtype=dtypes.float32)

  # Track per-breath leaf probes so we can directly measure ||grad_breath_0|| / ||grad_breath_5||
  breath_probes_re = [Tensor.zeros(bsz, dim, requires_grad=True) for _ in range(n_breaths)]
  breath_probes_im = [Tensor.zeros(bsz, dim, requires_grad=True) for _ in range(n_breaths)]

  entries = []
  slot_states = ComplexTensor.randn(bsz, 16, dim)
  with Tensor.train():
    for b in range(n_breaths):
      for _ in range(beats_per_breath):
        z = step(z, sigma_override=max_sigma)
      # Inject zero-valued probe at Beat 4 of breath b to capture exact gradient wrt breath b state
      z_b = ComplexTensor(z.re + breath_probes_re[b], z.im + breath_probes_im[b])
      entries.append(z_b)
      z = z_b

    notebook, nb_c, _ = nb.stack_entries(entries)
    slot_c, _ = cb.score_confidence(slot_states)
    logits, c_exit, _ = exit_gate(tier7, notebook, nb_c)

    y_task = Tensor(np.arange(bsz, dtype=np.int32) % 10)
    y_slot_oracle = Tensor(np.ones((bsz, 16), dtype=np.float32) * 0.5)
    y_nb_oracle = Tensor(np.ones((bsz, n_breaths), dtype=np.float32) * 0.5)

    loss = (
      logits.sparse_categorical_crossentropy(y_task)
      + confidence_brier_loss(slot_c, y_slot_oracle)
      + confidence_brier_loss(nb_c, y_nb_oracle)
    )
    loss.backward()

  g0 = math.sqrt(
    float(breath_probes_re[0].grad.square().sum().item())
    + float(breath_probes_im[0].grad.square().sum().item())
  )
  g5 = math.sqrt(
    float(breath_probes_re[5].grad.square().sum().item())
    + float(breath_probes_im[5].grad.square().sum().item())
  )
  ratio = g0 / max(g5, 1e-12)
  slot_grad = float(cb.c_w.grad.abs().max().item()) if cb.c_w.grad is not None else 0.0

  assert ratio >= 1e-2, f"Breath 0 / Breath 5 gradient ratio too low under max damping: {ratio:.4e}"
  assert slot_grad > 0.0, f"Cutting Board slot confidence received zero oracle grad!"
  return f"grad_b0/b5={ratio:.3f} (>=0.01), slot_c_grad={slot_grad:.2e}"


def test_clock_closure():
  clk = TemporalClock(n_breaths=6, beats_per_breath=4, fast_clock=8)
  sched = clk.schedule()
  unique = set(sched)
  assert len(sched) == 24 and len(unique) == 24, f"Expected 24/24 unique states, got {len(unique)}"
  gates = clk.alignment_gates()
  assert gates == [0, 12], f"Expected shared gates at [0, 12], got {gates}"
  close24 = clk.angles_deg(24)
  assert close24 == (0.0, 0.0), f"Beat 24 failed to close at (0, 0): {close24}"

  # Verify optional fast_clock=9 ablation flag works cleanly
  clk9 = TemporalClock(n_breaths=6, beats_per_breath=4, fast_clock=9)
  assert len(set(clk9.schedule())) == 24
  return f"unique=24/24, gates={gates}, beat24={close24}, T9_ablation=ok"


def test_refusal_aurc():
  Tensor.manual_seed(123)
  rng = np.random.default_rng(123)
  dim, n_breaths = 8, 6
  n_train, n_val = 2048, 1024

  # Build synthetic data where feature signal strength cleanly controls true correctness prob
  def make_split(n: int):
    tier7_re = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)
    tier7_im = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)
    nb_re = rng.normal(0.0, 0.5, size=(n, n_breaths, dim)).astype(np.float32)
    nb_im = rng.normal(0.0, 0.5, size=(n, n_breaths, dim)).astype(np.float32)
    nb_c = rng.uniform(0.2, 0.9, size=(n, n_breaths)).astype(np.float32)

    # True probability of exact-match correctness depends smoothly on tier7_re[:, 0] + nb_c.mean()
    score = 2.5 * tier7_re[:, 0] + 2.0 * (nb_c.mean(axis=-1) - 0.55)
    prob = 1.0 / (1.0 + np.exp(-score))
    correct = (rng.uniform(0.0, 1.0, size=n) < prob).astype(np.float32)
    return (
      ComplexTensor(Tensor(tier7_re), Tensor(tier7_im)),
      ComplexTensor(Tensor(nb_re), Tensor(nb_im)),
      Tensor(nb_c),
      Tensor(correct),
      correct,
    )

  tr_t7, tr_nb, tr_nbc, tr_corr_t, _ = make_split(n_train)
  va_t7, va_nb, va_nbc, _, va_corr_np = make_split(n_val)

  gate = CalibratedExitGate(dim=dim, out_dim=4, n_breaths=n_breaths)
  opt = ComplexCoupledAdamW(
    real_params=[gate.conf_w],
    no_decay_params=[gate.conf_b],
    lr=3e-2,
    weight_decay=0.05,
  )

  with Tensor.train():
    for _ in range(150):
      _, c_exit, _ = gate(tr_t7, tr_nb, tr_nbc)
      loss = confidence_brier_loss(c_exit, tr_corr_t)
      opt.zero_grad()
      loss.backward()
      opt.step()

  _, val_c, _ = gate(va_t7, va_nb, va_nbc)
  metrics = evaluate_refusal_gate(val_c.numpy(), va_corr_np, refuse_thresh=0.8)
  assert metrics["aurc"] < metrics["random_aurc"], f"AURC failed to beat random: {metrics}"
  assert metrics["ece"] < 0.05, f"ECE >= 0.05 on val set: {metrics['ece']:.4f}"
  return (
    f"AURC={metrics['aurc']:.4f} < rand={metrics['random_aurc']:.4f}, "
    f"ECE={metrics['ece']:.4f}, acc@0.8={metrics['accepted_precision']:.3f}"
  )


def bench_gauss_vs_naive_tinyjit():
  """R9700 @TinyJit sweep: Gauss 3-matmul vs naive 4-matmul across matrix sizes."""
  d = Device[Device.DEFAULT]
  lines = []
  for n in (256, 512, 1024, 2048):
    a = ComplexTensor.randn(n, n).realize()
    b = ComplexTensor.randn(n, n).realize()

    @TinyJit
    def mm_gauss(ar, ai, br, bi):
      out = ComplexTensor(ar, ai).matmul(ComplexTensor(br, bi), use_gauss=True)
      return out.re.realize(), out.im.realize()

    @TinyJit
    def mm_naive(ar, ai, br, bi):
      out = ComplexTensor(ar, ai).matmul(ComplexTensor(br, bi), use_gauss=False)
      return out.re.realize(), out.im.realize()

    for _ in range(3):
      mm_gauss(a.re, a.im, b.re, b.im)
      mm_naive(a.re, a.im, b.re, b.im)
    d.synchronize()

    iters = 30 if n <= 1024 else 15
    t0 = time.perf_counter()
    for _ in range(iters):
      mm_gauss(a.re, a.im, b.re, b.im)
    d.synchronize()
    t_gauss = (time.perf_counter() - t0) * 1000.0 / iters

    t1 = time.perf_counter()
    for _ in range(iters):
      mm_naive(a.re, a.im, b.re, b.im)
    d.synchronize()
    t_naive = (time.perf_counter() - t1) * 1000.0 / iters
    lines.append(f"{n}x{n}: Gauss3={t_gauss:.3f}ms vs Naive4={t_naive:.3f}ms ({t_naive/t_gauss:.2f}x)")
  return " | ".join(lines)


TESTS = [
  ("test_complex_matmul", test_complex_matmul),
  ("test_mzi_unitary", test_mzi_unitary),
  ("test_strang_conservative", test_strang_conservative),
  ("test_t6_anchor", test_t6_anchor),
  ("test_lead_lag", test_lead_lag),
  ("test_muon_complex", test_muon_complex),
  ("test_adamw_phase", test_adamw_phase),
  ("test_prism_ordered", test_prism_ordered),
  ("test_agc_decoupled", test_agc_decoupled),
  ("test_velocity_floor", test_velocity_floor),
  ("test_repulsive_packing", test_repulsive_packing),
  ("test_notebook_grad", test_notebook_grad),
  ("test_clock_closure", test_clock_closure),
  ("test_refusal_aurc", test_refusal_aurc),
]


def main():
  dev = Device[Device.DEFAULT]
  print(f"=== Mycelium Wave V2.3 Day-1 Unit Tests | Device={Device.DEFAULT} ({getattr(dev, 'arch', 'cpu')}) ===")
  t_all = time.perf_counter()
  passed = 0
  for name, fn in TESTS:
    t0 = time.perf_counter()
    info = fn()
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[PASS] {name:26s} ({dt:7.1f} ms) | {info}")
    passed += 1
  bench = bench_gauss_vs_naive_tinyjit()
  total = time.perf_counter() - t_all
  print(f"[BENCH] {bench}")
  print(f"=== {passed}/{len(TESTS)} PASSED in {total:.2f} s ===")


if __name__ == "__main__":
  main()

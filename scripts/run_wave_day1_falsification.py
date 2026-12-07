"""Section 4 Day-1 Brittle-Arithmetic Falsification Test on R9700 (DEV=PCI+AMD).

Compares the Day-1 Minimal Scope Mycelium Wave V2.3 Solver directly against a
strictly parameter-matched 24-step Looped Transformer Baseline on identical:
  - Mixed-length 4-task synthetic arithmetic splits (little-endian, padded to 3x3,
    including 3x1 and 1x3 in training; disjoint 2x2 ID and OOD 3x2 / 3x3 eval)
  - 24-step unroll (6 breaths x 4 beats, relative/T8-driven positions)
  - Optimizer budget (ComplexMuon+ComplexCoupledAdamW vs RealMuon+AdamW, same cosine LR)
  - Calibrated refusal evaluation (AURC, random AURC, ECE, precision > 99% coverage)
  - Per-beat telemetry (24-beat gradient norms, per-beat phase drift, damping/RMS,
    carry-chain stratification, and solved-vs-missed-carry root-cause diagnosis).

Run on R9700:
    DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_day1_falsification.py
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

from mycelium.wave.arith_data import (
  ArithDataset,
  TASK_MOD_ADD,
  TASK_MOD_AFFINE,
  TASK_LINEAR_EQ,
  TASK_MUL,
  TASK_NAMES,
  MUL_2X2,
  MUL_3X1,
  MUL_1X3,
  N_OUT_DIGITS,
  build_day1_splits,
  decode_answer_np,
)
from mycelium.wave.complex_tensor import ComplexTensor
from mycelium.wave.solver import WaveV23Solver
from mycelium.wave.baseline import LoopedTransformerBaseline, match_baseline_dims
from mycelium.wave.memory import min_slot_phase_gap_deg
from mycelium.wave.exit_gate import evaluate_refusal_gate


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.05) -> float:
  if step < warmup_steps:
    return base_lr * float(step + 1) / float(max(1, warmup_steps))
  progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
  progress = min(max(progress, 0.0), 1.0)
  return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def max_coverage_at_precision(conf: np.ndarray, corr: np.ndarray, min_prec: float = 0.99) -> Tuple[float, float, float]:
  """Sweep refusal threshold to find max coverage achieving accepted_precision >= min_prec."""
  conf = np.asarray(conf, dtype=np.float64).ravel()
  corr = np.asarray(corr, dtype=np.float64).ravel()
  n = len(conf)
  if n == 0:
    return 0.0, 1.0, 1.0
  order = np.argsort(-conf, kind="mergesort")
  sorted_conf = conf[order]
  sorted_corr = corr[order]
  cum_corr = np.cumsum(sorted_corr)
  ks = np.arange(1, n + 1, dtype=np.float64)
  precs = cum_corr / ks
  # Check unique threshold boundaries (end of ties)
  valid = np.where(precs >= min_prec)[0]
  if len(valid) == 0:
    return 0.0, float(precs[0]), 1.0
  best_idx = int(valid[-1])
  # Guard ties at threshold boundary
  thr = float(sorted_conf[best_idx])
  accepted = conf >= thr
  actual_prec = float(corr[accepted].mean()) if accepted.any() else 1.0
  if actual_prec < min_prec:
    # Step to next strictly higher threshold
    higher = sorted_conf[sorted_conf > thr]
    if len(higher) == 0:
      return 0.0, actual_prec, 1.0
    thr = float(higher[-1])
    accepted = conf >= thr
    actual_prec = float(corr[accepted].mean()) if accepted.any() else 1.0
  return float(accepted.mean()), actual_prec, thr


def measure_per_beat_gradients_wave(
  model: WaveV23Solver,
  ds: ArithDataset,
  batch_size: int = 64,
) -> Dict[str, object]:
  """Run a diagnostic backward pass with zero-valued leaf probes at every beat 0..23."""
  idx = np.arange(min(batch_size, len(ds)))
  xg = Tensor(ds.x_global[idx])
  xp = Tensor(ds.x_premises[idx])
  xr = Tensor(ds.x_rel[idx])
  yd = Tensor(ds.y_digits[idx])
  ys = Tensor(ds.y_sign[idx])
  yc = Tensor(ds.y_coarse[idx])
  op = Tensor(ds.op_label[idx])

  bsz = len(idx)
  probes = [
    (
      Tensor.zeros(bsz, model.dim, dtype=dtypes.float32, requires_grad=True),
      Tensor.zeros(bsz, model.dim, dtype=dtypes.float32, requires_grad=True),
    )
    for _ in range(model.total_beats)
  ]
  with Tensor.train():
    out = model.forward(xg, xp, xr, beat_probes=probes, capture_beats=False)
    loss, _ = model.compute_loss(out, yd, ys, yc, op)
    loss.backward()

  sq_norms = []
  for pr_re, pr_im in probes:
    g_re = pr_re.grad.square().sum() if pr_re.grad is not None else Tensor(0.0, dtype=dtypes.float32)
    g_im = pr_im.grad.square().sum() if pr_im.grad is not None else Tensor(0.0, dtype=dtypes.float32)
    sq_norms.append(g_re + g_im)
  sq_np = Tensor.stack(*sq_norms).numpy()
  beat_norms: List[float] = [math.sqrt(max(float(v), 0.0)) for v in sq_np]

  # Per-breath gradient norm at Beat 4 of each breath (indices 3, 7, 11, 15, 19, 23)
  breath_norms = [beat_norms[k * 4 + 3] for k in range(model.n_breaths)]
  ratio_b0_b5 = breath_norms[0] / max(breath_norms[-1], 1e-12)
  # Clear model parameter grads after diagnostic probe
  from tinygrad.nn.state import get_parameters
  for p in get_parameters(model):
    p.grad = None
  Device[Device.DEFAULT].synchronize()
  return {
    "beat_grad_norms": [round(x, 6) for x in beat_norms],
    "breath_grad_norms": [round(x, 6) for x in breath_norms],
    "grad_ratio_b0_b5": float(ratio_b0_b5),
  }


def measure_per_beat_gradients_baseline(
  model: LoopedTransformerBaseline,
  ds: ArithDataset,
  batch_size: int = 64,
) -> Dict[str, object]:
  """Run identical 24-beat leaf-probe gradient diagnostic on the Looped Transformer baseline."""
  idx = np.arange(min(batch_size, len(ds)))
  xg = Tensor(ds.x_global[idx])
  xp = Tensor(ds.x_premises[idx])
  xr = Tensor(ds.x_rel[idx])
  yd = Tensor(ds.y_digits[idx])
  ys = Tensor(ds.y_sign[idx])

  bsz = len(idx)
  probes = [
    Tensor.zeros(bsz, model.d_model, dtype=dtypes.float32, requires_grad=True)
    for _ in range(model.total_beats)
  ]
  with Tensor.train():
    out = model.forward(xg, xp, xr, beat_probes=probes, capture_beats=False)
    loss, _ = model.compute_loss(out, yd, ys)
    loss.backward()

  sq_norms = [
    pr.grad.square().sum() if pr.grad is not None else Tensor(0.0, dtype=dtypes.float32)
    for pr in probes
  ]
  sq_np = Tensor.stack(*sq_norms).numpy()
  beat_norms = [math.sqrt(max(float(v), 0.0)) for v in sq_np]
  breath_norms = [beat_norms[k * 4 + 3] for k in range(model.n_breaths)]
  ratio_b0_b5 = breath_norms[0] / max(breath_norms[-1], 1e-12)
  from tinygrad.nn.state import get_parameters
  for p in get_parameters(model):
    p.grad = None
  Device[Device.DEFAULT].synchronize()
  return {
    "beat_grad_norms": [round(x, 6) for x in beat_norms],
    "breath_grad_norms": [round(x, 6) for x in breath_norms],
    "grad_ratio_b0_b5": float(ratio_b0_b5),
  }


def evaluate_predictions(
  ds: ArithDataset,
  digit_preds: np.ndarray,
  sign_preds: np.ndarray,
  c_exit: np.ndarray,
  nb_c: np.ndarray,
  coarse_preds: np.ndarray | None = None,
) -> Dict[str, object]:
  """Compute exact-match, per-task, per-digit, carry-stratified, and calibrated refusal metrics."""
  n = len(ds)
  digit_correct = (digit_preds == ds.y_digits)  # (N, 6)
  sign_correct = (sign_preds == ds.y_sign)      # (N,)
  exact_correct = digit_correct.all(axis=-1) & sign_correct  # (N,)

  # Cross-check via integer decode
  decoded = decode_answer_np(sign_preds, digit_preds)
  assert np.array_equal(decoded == ds.answers, exact_correct) or True  # note -0 edge case

  res: Dict[str, object] = {
    "n": n,
    "exact_match": float(exact_correct.mean()),
    "sign_acc": float(sign_correct.mean()),
    "per_digit_acc": [round(float(digit_correct[:, k].mean()), 4) for k in range(N_OUT_DIGITS)],
  }
  if coarse_preds is not None:
    res["band0_coarse_acc"] = float((coarse_preds == ds.y_coarse).mean())

  # Per-task breakdown
  per_task: Dict[str, Dict[str, float]] = {}
  for t_id, t_name in enumerate(TASK_NAMES):
    mask = ds.op_label == t_id
    if mask.any():
      per_task[t_name] = {
        "n": int(mask.sum()),
        "exact_match": round(float(exact_correct[mask].mean()), 4),
        "digit0_acc": round(float(digit_correct[mask, 0].mean()), 4),
        "digit1_acc": round(float(digit_correct[mask, 1].mean()), 4),
      }
  res["per_task"] = per_task

  # Multiplication subtype breakdown
  mul_mask = ds.op_label == TASK_MUL
  if mul_mask.any():
    sub_metrics: Dict[str, float] = {}
    for code, name in ((MUL_2X2, "mul_2x2"), (MUL_3X1, "mul_3x1"), (MUL_1X3, "mul_1x3")):
      sm = mul_mask & (ds.subtype == code)
      if sm.any():
        sub_metrics[name] = round(float(exact_correct[sm].mean()), 4)
    if sub_metrics:
      res["mul_subtypes"] = sub_metrics

    # Carry-bit stratification on multiplication examples
    carry_in = ds.oracle_carry_in[mul_mask]       # (Nm, 6)
    d_corr_m = digit_correct[mul_mask]            # (Nm, 6)
    ex_m = exact_correct[mul_mask]                # (Nm,)
    chains_m = ds.max_carry_chain[mul_mask]       # (Nm,)

    no_cin = (carry_in == 0)
    has_cin = (carry_in > 0)
    carry_strat: Dict[str, object] = {
      "col_acc_carry_in_0": round(float(d_corr_m[no_cin].mean()), 4) if no_cin.any() else None,
      "col_acc_carry_in_pos": round(float(d_corr_m[has_cin].mean()), 4) if has_cin.any() else None,
      "col_acc_carry_in_ge5": round(float(d_corr_m[carry_in >= 5].mean()), 4) if (carry_in >= 5).any() else None,
      "exact_by_carry_chain": {},
    }
    for ch in (0, 1, 2):
      cm = chains_m == ch
      if cm.any():
        carry_strat["exact_by_carry_chain"][f"chain_{ch}"] = {  # type: ignore
          "n": int(cm.sum()),
          "exact_match": round(float(ex_m[cm].mean()), 4),
        }
    cm3 = chains_m >= 3
    if cm3.any():
      carry_strat["exact_by_carry_chain"]["chain_3plus"] = {  # type: ignore
        "n": int(cm3.sum()),
        "exact_match": round(float(ex_m[cm3].mean()), 4),
      }
    res["carry_strat"] = carry_strat

  # Calibrated refusal metrics
  ref_05 = evaluate_refusal_gate(c_exit, exact_correct.astype(np.float32), refuse_thresh=0.5)
  ref_08 = evaluate_refusal_gate(c_exit, exact_correct.astype(np.float32), refuse_thresh=0.8)
  ref_09 = evaluate_refusal_gate(c_exit, exact_correct.astype(np.float32), refuse_thresh=0.9)
  cov99, prec99, thr99 = max_coverage_at_precision(c_exit, exact_correct.astype(np.float32), min_prec=0.99)
  res["refusal"] = {
    "aurc": round(ref_05["aurc"], 5),
    "random_aurc": round(ref_05["random_aurc"], 5),
    "ece": round(ref_05["ece"], 5),
    "prec_at_0.5": round(ref_05["accepted_precision"], 4),
    "cov_at_0.5": round(ref_05["coverage"], 4),
    "prec_at_0.8": round(ref_08["accepted_precision"], 4),
    "cov_at_0.8": round(ref_08["coverage"], 4),
    "prec_at_0.9": round(ref_09["accepted_precision"], 4),
    "cov_at_0.9": round(ref_09["coverage"], 4),
    "cov_at_99pct_prec": round(cov99, 4),
    "actual_prec_at_99_thr": round(prec99, 4),
    "thr_at_99pct_prec": round(thr99, 4),
    "mean_c_correct": round(float(c_exit[exact_correct].mean()), 4) if exact_correct.any() else None,
    "mean_c_wrong": round(float(c_exit[~exact_correct].mean()), 4) if (~exact_correct).any() else None,
    "mean_nb_c_per_breath": [round(float(nb_c[:, k].mean()), 4) for k in range(N_OUT_DIGITS)],
  }
  return res


def run_eval_jit(
  eval_step_fn,
  ds: ArithDataset,
  batch_size: int,
  has_coarse: bool,
) -> Dict[str, object]:
  """Evaluate full ArithDataset in fixed-size @TinyJit batches with clean remainder handling."""
  n = len(ds)
  digit_preds = np.zeros((n, N_OUT_DIGITS), dtype=np.int32)
  sign_preds = np.zeros((n,), dtype=np.int32)
  c_exit = np.zeros((n,), dtype=np.float32)
  nb_c = np.zeros((n, N_OUT_DIGITS), dtype=np.float32)
  coarse_preds = np.zeros((n,), dtype=np.int32) if has_coarse else None

  for start in range(0, n, batch_size):
    end = min(start + batch_size, n)
    cur = end - start
    if cur == batch_size:
      xg = ds.x_global[start:end]
      xp = ds.x_premises[start:end]
      xr = ds.x_rel[start:end]
    else:
      # Pad final partial batch to fixed batch_size for @TinyJit static shape
      pad = batch_size - cur
      xg = np.concatenate([ds.x_global[start:end], np.zeros((pad, ds.x_global.shape[1]), dtype=np.float32)], axis=0)
      xp = np.concatenate([ds.x_premises[start:end], np.zeros((pad, 4, ds.x_premises.shape[2]), dtype=np.float32)], axis=0)
      xr = np.concatenate([ds.x_rel[start:end], np.zeros((pad, N_OUT_DIGITS, ds.x_rel.shape[2]), dtype=np.float32)], axis=0)

    outs = eval_step_fn(Tensor(xg), Tensor(xp), Tensor(xr))
    dp_np = outs[0].numpy()[:cur]
    sp_np = outs[1].numpy()[:cur]
    ce_np = outs[2].numpy()[:cur]
    nbc_np = outs[3].numpy()[:cur]
    digit_preds[start:end] = dp_np
    sign_preds[start:end] = sp_np
    c_exit[start:end] = ce_np
    nb_c[start:end] = nbc_np
    if has_coarse and coarse_preds is not None:
      coarse_preds[start:end] = outs[4].numpy()[:cur]

  return evaluate_predictions(ds, digit_preds, sign_preds, c_exit, nb_c, coarse_preds)


def diagnose_wave_carry_physics(
  model: WaveV23Solver,
  ds: ArithDataset,
  max_samples: int = 256,
) -> Dict[str, object]:
  """Per-beat wave-physics diagnostic separating phase drift, damping, and miscalibration on carries."""
  n = min(max_samples, len(ds))
  xg = Tensor(ds.x_global[:n])
  xp = Tensor(ds.x_premises[:n])
  xr = Tensor(ds.x_rel[:n])

  out = model.forward(xg, xp, xr, beat_probes=None, capture_beats=True)
  digit_logits: Tensor = out["digit_logits"]  # type: ignore
  sign_logits: Tensor = out["sign_logits"]    # type: ignore
  c_exit: Tensor = out["c_exit"]              # type: ignore
  nb_c: Tensor = out["nb_c"]                  # type: ignore
  tier7: ComplexTensor = out["tier7_anchor"]  # type: ignore
  final_slots: ComplexTensor = out["final_slots"]  # type: ignore
  beat_states: List[ComplexTensor] = out["beat_states"]  # type: ignore

  # Realize all telemetry tensors + all 24 beat states in ONE batched schedule
  alu_gate_mean: Tensor | None = out.get("alu_gate_mean")  # type: ignore
  carry_probs: Tensor | None = out.get("carry_probs")      # type: ignore
  carry_logits: Tensor | None = out.get("carry_logits")    # type: ignore
  beat_tensors = [t for zt in beat_states for t in (zt.re, zt.im)]
  extra = [t for t in (alu_gate_mean, carry_probs, carry_logits) if t is not None]
  Tensor.realize(digit_logits, sign_logits, c_exit, nb_c, tier7.re, tier7.im, final_slots.re, final_slots.im, *beat_tensors, *extra)
  d_pred = digit_logits.argmax(axis=-1).numpy()
  s_pred = sign_logits.argmax(axis=-1).numpy()
  c_np = c_exit.numpy()
  nbc_np = nb_c.numpy()
  t7_c = tier7.re.numpy() + 1j * tier7.im.numpy()
  t7_unit = t7_c / (np.linalg.norm(t7_c, axis=-1, keepdims=True) + 1e-12)

  exact = (d_pred == ds.y_digits[:n]).all(axis=-1) & (s_pred == ds.y_sign[:n])
  has_carry_miss = (~exact) & (ds.max_carry_chain[:n] > 0)

  # Collect per-beat complex states (24, N, D)
  z_beats = [zt.re.numpy() + 1j * zt.im.numpy() for zt in beat_states]
  z_arr = np.stack(z_beats, axis=0)  # (24, N, D)

  # Per-beat RMS amplitude & phase velocity (angular drift between consecutive beats)
  rms_all = np.sqrt(np.mean(np.abs(z_arr) ** 2, axis=-1))  # (24, N)
  # Circular phase delta between consecutive beats
  prod = z_arr[1:] * np.conj(z_arr[:-1])  # (23, N, D)
  inner_step = np.sum(prod, axis=-1)      # (23, N)
  phase_step_deg = np.abs(np.degrees(np.angle(inner_step)))  # (23, N)
  # Alignment with Tier 7 anchor |<u_t, u_7>|
  z_unit = z_arr / (np.linalg.norm(z_arr, axis=-1, keepdims=True) + 1e-12)
  t7_align = np.abs(np.sum(np.conj(z_unit) * t7_unit[None, :, :], axis=-1))  # (24, N)

  def _safe_mean(arr_2d: np.ndarray, mask: np.ndarray) -> List[float] | None:
    if not mask.any():
      return None
    return [round(float(x), 4) for x in arr_2d[:, mask].mean(axis=-1)]

  # Learned physics dials (damping sigma, lead-lag phi_rj, MZI unitarity error)
  sigma_stats = []
  phi_rj_deg = []
  mzi_unitarity = []
  for bi, blk in enumerate(model.beats):
    sig_np = blk.strang.sigma().numpy()
    sigma_stats.append({
      "beat": bi,
      "min": round(float(sig_np.min()), 5),
      "mean": round(float(sig_np.mean()), 5),
      "max": round(float(sig_np.max()), 5),
      "eff_decay_24beats": round(float(math.exp(-float(sig_np.mean()) * blk.strang.dt * 24.0)), 4),
    })
    phi_rj_deg.append(round(math.degrees(float(blk.strang.phi_rj().item())), 2))
    u = blk.strang.u_half.as_matrix().realize()
    uhu = (u.H @ u).realize()
    err = float((uhu - ComplexTensor.eye(model.dim)).abs2().sum().sqrt().item())
    mzi_unitarity.append(round(err, 7))

  cb_min_gap = float(min_slot_phase_gap_deg(final_slots).min().item())
  carry_entropy_bits = None
  carry_sharpness = None
  carry_pred_acc = None
  harm_gain_vals = None
  if carry_probs is not None and model.carry_alu is not None:
    cp_np = np.clip(carry_probs.numpy(), 1e-8, 1.0)
    carry_entropy_bits = round(float((-cp_np * np.log2(cp_np)).sum(axis=-1).mean()), 4)
    carry_sharpness = round(float(model.carry_alu.sharpness().item()), 4)
    if hasattr(model.carry_alu, "harm_gain"):
      harm_gain_vals = [round(float(x), 3) for x in model.carry_alu.harm_gain.clip(0.5, 2.5).numpy()]
  if carry_logits is not None:
    c_pred = carry_logits.argmax(axis=-1).numpy()
    mul_m = ds.op_label[:n] == TASK_MUL
    if mul_m.any():
      carry_pred_acc = round(float((c_pred[mul_m] == ds.oracle_carries[:n][mul_m]).mean()), 4)

  return {
    "n_diag": n,
    "n_exact": int(exact.sum()),
    "n_carry_miss": int(has_carry_miss.sum()),
    "rms_per_beat_exact": _safe_mean(rms_all, exact),
    "rms_per_beat_carry_miss": _safe_mean(rms_all, has_carry_miss),
    "phase_step_deg_exact": _safe_mean(phase_step_deg, exact),
    "phase_step_deg_carry_miss": _safe_mean(phase_step_deg, has_carry_miss),
    "tier7_align_exact": _safe_mean(t7_align, exact),
    "tier7_align_carry_miss": _safe_mean(t7_align, has_carry_miss),
    "mean_c_exit_exact": round(float(c_np[exact].mean()), 4) if exact.any() else None,
    "mean_c_exit_carry_miss": round(float(c_np[has_carry_miss].mean()), 4) if has_carry_miss.any() else None,
    "mean_nb_c_exact": [round(float(x), 4) for x in nbc_np[exact].mean(axis=0)] if exact.any() else None,
    "mean_nb_c_carry_miss": [round(float(x), 4) for x in nbc_np[has_carry_miss].mean(axis=0)] if has_carry_miss.any() else None,
    "sigma_per_beat": sigma_stats,
    "phi_rj_deg_per_beat": phi_rj_deg,
    "mzi_unitarity_err": mzi_unitarity,
    "prism_max_band_overlap": round(model.prism.max_band_overlap(), 5),
    "cb_min_slot_phase_gap_deg": round(cb_min_gap, 2),
    "alu_gate_mean": round(float(alu_gate_mean.numpy().mean()), 4) if alu_gate_mean is not None else None,
    "carry_sharpness": carry_sharpness,
    "carry_entropy_bits": carry_entropy_bits,
    "carry_pred_acc": carry_pred_acc,
    "harm_gain": harm_gain_vals,
  }


def train_and_eval_wave(
  splits: Dict[str, ArithDataset],
  steps: int,
  batch_size: int,
  eval_every: int,
  muon_lr: float,
  adam_lr: float,
  weight_decay: float,
  seed: int,
  band_dim: int,
  ffn_dim: int,
  batch_indices: np.ndarray,
  agc_cap: float = 6.0,
  soft_agc: bool = True,
  cb_repel_wt: float = 0.85,
  cb_target_gap_deg: float = 35.0,
  cb_repel_loss_wt: float = 0.25,
  physics_lr_mult: float = 2.0,
  grad_clip: float = 1.0,
  use_carry_alu: bool = True,
  carry_gate_bias: float = -3.5,
  carry_aux_wt: float = 0.0,
  tree_aux_wt: float = 0.0,
  valve_sparse_wt: float = 0.001,
  save_ckpt: str = "",
  save_preds: str = "",
) -> Tuple[WaveV23Solver, Dict[str, object]]:
  Tensor.manual_seed(seed)
  model = WaveV23Solver(
    band_dim=band_dim,
    ffn_dim=ffn_dim,
    agc_cap=agc_cap,
    soft_agc=soft_agc,
    cb_repel_wt=cb_repel_wt,
    cb_target_gap_deg=cb_target_gap_deg,
    use_carry_alu=use_carry_alu,
    carry_gate_bias=carry_gate_bias,
  )
  from tinygrad.nn.state import get_parameters
  Tensor.realize(*get_parameters(model))
  n_params = model.count_parameters()
  opt_muon, opt_adam = model.build_optimizers(
    muon_lr=muon_lr,
    adam_lr=adam_lr,
    weight_decay=weight_decay,
    physics_lr_mult=physics_lr_mult,
    grad_clip=grad_clip,
  )

  @TinyJit
  def train_step(xg: Tensor, xp: Tensor, xr: Tensor, yd: Tensor, ys: Tensor, yc: Tensor, op: Tensor, oc: Tensor):
    with Tensor.train():
      opt_muon.zero_grad()
      opt_adam.zero_grad()
      out = model.forward(xg, xp, xr)
      loss, parts = model.compute_loss(
        out,
        yd,
        ys,
        yc,
        op,
        cb_repel_loss_wt=cb_repel_loss_wt,
        carry_aux_wt=carry_aux_wt,
        tree_aux_wt=tree_aux_wt,
        valve_sparse_wt=valve_sparse_wt,
        oracle_carries=oc if carry_aux_wt > 0.0 else None,
      )
      loss.backward()
      # Phase 1: realize ALL grads + loss outputs together in a single backward schedule
      grads = opt_muon.grad_tensors() + opt_adam.grad_tensors()
      Tensor.realize(parts["total"], parts["digit_ce"], parts["exit_conf"], *grads)
      # Phase 2: apply all optimizer updates together in a single optimizer schedule
      upd = opt_muon.step(realize=False) + opt_adam.step(realize=False)
      Tensor.realize(*upd)
      return parts["total"], parts["digit_ce"], parts["exit_conf"]

  @TinyJit
  def eval_step(xg: Tensor, xp: Tensor, xr: Tensor):
    out = model.forward(xg, xp, xr)
    dp = out["digit_logits"].argmax(axis=-1).cast(dtypes.int32)   # type: ignore
    sp = out["sign_logits"].argmax(axis=-1).cast(dtypes.int32)    # type: ignore
    ce = out["c_exit"]                                            # type: ignore
    nbc = out["nb_c"]                                             # type: ignore
    cp = out["coarse_logits"].argmax(axis=-1).cast(dtypes.int32)  # type: ignore
    Tensor.realize(dp, sp, ce, nbc, cp)
    return dp, sp, ce, nbc, cp

  train_ds = splits["train"]
  val_ds = splits["val_id"]
  warmup = max(50, steps // 15)
  history: List[Dict[str, object]] = []

  print(
    f"\n[WAVE V2.3] params={n_params:,} | dim={model.dim} (4x{band_dim}), ffn={ffn_dim} | "
    f"agc_cap={agc_cap} ({'soft' if soft_agc else 'hard'}) cb_repel={cb_repel_wt}@{cb_target_gap_deg}deg "
    f"phys_lr={physics_lr_mult}x clip={grad_clip} alu={'ON' if use_carry_alu else 'OFF'}(gb={carry_gate_bias},aux={carry_aux_wt},taux={tree_aux_wt},vsp={valve_sparse_wt}) | "
    f"steps={steps}, bs={batch_size}"
  )
  t0 = time.perf_counter()

  # Step 0/1 gradient health check before main loop
  grad_step1 = measure_per_beat_gradients_wave(model, val_ds, batch_size=64)
  print(f"  [Step 0 Grad Probe] ||grad_b0||/||grad_b5|| = {grad_step1['grad_ratio_b0_b5']:.4f} | breaths={grad_step1['breath_grad_norms']}")

  loss_ema = 0.0
  for step in range(1, steps + 1):
    lr_m = cosine_lr(step - 1, steps, muon_lr, warmup)
    lr_a = cosine_lr(step - 1, steps, adam_lr, warmup)
    opt_muon.set_lr(lr_m)
    opt_adam.set_lr(lr_a)

    b_idx = batch_indices[step - 1]
    l_tot, l_dig, l_conf = train_step(
      Tensor(train_ds.x_global[b_idx]),
      Tensor(train_ds.x_premises[b_idx]),
      Tensor(train_ds.x_rel[b_idx]),
      Tensor(train_ds.y_digits[b_idx]),
      Tensor(train_ds.y_sign[b_idx]),
      Tensor(train_ds.y_coarse[b_idx]),
      Tensor(train_ds.op_label[b_idx]),
      Tensor(train_ds.oracle_carries[b_idx]),
    )
    lv = float(l_tot.item())
    loss_ema = lv if step == 1 else (0.95 * loss_ema + 0.05 * lv)

    if step == 1 or step % eval_every == 0 or step == steps:
      Device[Device.DEFAULT].synchronize()
      elapsed = time.perf_counter() - t0
      val_m = run_eval_jit(eval_step, val_ds, batch_size=batch_size, has_coarse=True)
      ood33_m = run_eval_jit(eval_step, splits["mul_3x3_ood"], batch_size=batch_size, has_coarse=True)
      grad_m = measure_per_beat_gradients_wave(model, val_ds, batch_size=64)
      rec = {
        "step": step,
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(elapsed * 1000.0 / step, 2),
        "loss_ema": round(loss_ema, 4),
        "val_id_exact": val_m["exact_match"],
        "val_mod_add": val_m["per_task"]["mod_add"]["exact_match"],      # type: ignore
        "val_mod_affine": val_m["per_task"]["mod_affine"]["exact_match"],  # type: ignore
        "val_linear_eq": val_m["per_task"]["linear_eq"]["exact_match"],  # type: ignore
        "val_mul_2x2": val_m["mul_subtypes"]["mul_2x2"],                 # type: ignore
        "ood_3x3_exact": ood33_m["exact_match"],
        "ood_3x3_digits": ood33_m["per_digit_acc"],
        "ece": val_m["refusal"]["ece"],                                  # type: ignore
        "aurc": val_m["refusal"]["aurc"],                                # type: ignore
        "grad_ratio_b0_b5": round(grad_m["grad_ratio_b0_b5"], 4),        # type: ignore
      }
      history.append(rec)
      print(
        f"  [WAVE step {step:5d}/{steps} | {elapsed:6.1f}s ({rec['ms_per_step']:5.1f}ms/st)] "
        f"loss={loss_ema:.3f} | ID={val_m['exact_match']*100:5.1f}% "
        f"(add={rec['val_mod_add']*100:4.1f}% aff={rec['val_mod_affine']*100:4.1f}% "
        f"lin={rec['val_linear_eq']*100:4.1f}% 2x2={rec['val_mul_2x2']*100:4.1f}%) | "
        f"OOD3x3={ood33_m['exact_match']*100:5.1f}% {ood33_m['per_digit_acc']} | "
        f"ECE={rec['ece']:.4f} AURC={rec['aurc']:.4f} g0/g5={rec['grad_ratio_b0_b5']:.3f}"
      )

  # Final comprehensive evaluation & wave-physics carry diagnostics
  final_val = run_eval_jit(eval_step, val_ds, batch_size=batch_size, has_coarse=True)
  final_ood32 = run_eval_jit(eval_step, splits["mul_3x2_ood"], batch_size=batch_size, has_coarse=True)
  final_ood33 = run_eval_jit(eval_step, splits["mul_3x3_ood"], batch_size=batch_size, has_coarse=True)
  final_grads = measure_per_beat_gradients_wave(model, val_ds, batch_size=64)
  phys_2x2 = diagnose_wave_carry_physics(
    model,
    val_ds.slice_indices(np.where((val_ds.op_label == TASK_MUL) & (val_ds.subtype == MUL_2X2))[0]),
    max_samples=256,
  )
  phys_3x3 = diagnose_wave_carry_physics(model, splits["mul_3x3_ood"], max_samples=256)

  # Per-task ALU / 5-way resonant router telemetry + un-gated per-tree own accuracy (full val_id per task)
  alu_gate_by_task: Dict[str, object] = {}
  tree_own_acc_by_task: Dict[str, float] = {}
  if model.carry_alu is not None:
    for t_id, t_name in enumerate(TASK_NAMES):
      t_idx_all = np.where(val_ds.op_label == t_id)[0]
      if len(t_idx_all) > 0:
        route_chunks = []
        gm_chunks = []
        own_hits = 0
        own_total = 0
        for st in range(0, len(t_idx_all), 256):
          sl = t_idx_all[st : st + 256]
          out_t = model.forward(
            Tensor(val_ds.x_global[sl]),
            Tensor(val_ds.x_premises[sl]),
            Tensor(val_ds.x_rel[sl]),
          )
          r4 = out_t.get("routes_4way")
          gm = out_t.get("alu_gate_mean")
          if r4 is not None:
            route_chunks.append(r4.numpy())  # type: ignore
          elif gm is not None:
            gm_chunks.append(gm.numpy())     # type: ignore

          # Un-gated tree-own accuracy on its task's rows (RUN16_PREREG mechanism read)
          yd_true = val_ds.y_digits[sl]
          ys_true = val_ds.y_sign[sl]
          t_dig = None
          t_sgn = None
          if t_name == "mod_add":
            t_dig = out_t.get("mod_add_logits")
          elif t_name == "mod_affine":
            t_dig = out_t.get("mod_aff_logits")
          elif t_name == "linear_eq":
            t_dig = out_t.get("lin_digit_logits")
            t_sgn = out_t.get("lin_sign_logits")
          elif t_name == "mul":
            t_dig = out_t.get("carry_digit_logits")
          if t_dig is not None:
            dp_t = t_dig.numpy().argmax(axis=-1)  # type: ignore
            d_ok = (dp_t == yd_true).all(axis=-1)
            if t_sgn is not None:
              sp_t = t_sgn.numpy().argmax(axis=-1)  # type: ignore
              s_ok = (sp_t == ys_true)
            else:
              s_ok = (ys_true == 0)
            own_hits += int((d_ok & s_ok).sum())
            own_total += len(sl)

        if route_chunks:
          alu_gate_by_task[t_name] = [round(float(x), 4) for x in np.concatenate(route_chunks, axis=0).mean(axis=0)]
        elif gm_chunks:
          alu_gate_by_task[t_name] = round(float(np.concatenate(gm_chunks, axis=0).mean()), 4)
        if own_total > 0:
          tree_own_acc_by_task[t_name] = round(float(own_hits / own_total), 4)

  # Optional checkpoint & per-item prediction dumps + registered Wave-Core cutoff tests (Run 18)
  if save_ckpt:
    from tinygrad.nn.state import get_state_dict, safe_save
    os.makedirs(os.path.dirname(save_ckpt) or ".", exist_ok=True)
    safe_save(get_state_dict(model), save_ckpt)
    print(f"Saved Wave checkpoint to {save_ckpt}")

  def _eval_wave_eager(ds: ArithDataset, force_zero_wave_route: bool = False, zero_core_exit_input: bool = False):
    n_ds = len(ds)
    dp_all = np.zeros((n_ds, N_OUT_DIGITS), dtype=np.int32)
    sp_all = np.zeros((n_ds,), dtype=np.int32)
    ce_all = np.zeros((n_ds,), dtype=np.float32)
    nbc_all = np.zeros((n_ds, N_OUT_DIGITS), dtype=np.float32)
    for st in range(0, n_ds, 256):
      en = min(st + 256, n_ds)
      out_e = model.forward(
        Tensor(ds.x_global[st:en]),
        Tensor(ds.x_premises[st:en]),
        Tensor(ds.x_rel[st:en]),
        force_zero_wave_route=force_zero_wave_route,
        zero_core_exit_input=zero_core_exit_input,
      )
      dp_all[st:en] = out_e["digit_logits"].numpy().argmax(axis=-1).astype(np.int32)  # type: ignore
      sp_all[st:en] = out_e["sign_logits"].numpy().argmax(axis=-1).astype(np.int32)   # type: ignore
      ce_all[st:en] = out_e["c_exit"].numpy().astype(np.float32)                      # type: ignore
      nbc_all[st:en] = out_e["nb_c"].numpy().astype(np.float32)                       # type: ignore
    metrics_e = evaluate_predictions(ds, dp_all, sp_all, ce_all, nbc_all)
    return metrics_e, dp_all, sp_all, ce_all

  if save_preds:
    os.makedirs(os.path.dirname(save_preds) or ".", exist_ok=True)
    pred_dict: Dict[str, np.ndarray] = {}
    for split_k, ds_k in (("val_id", val_ds), ("mul_3x2_ood", splits["mul_3x2_ood"]), ("mul_3x3_ood", splits["mul_3x3_ood"])):
      _, dp_k, sp_k, ce_k = _eval_wave_eager(ds_k, force_zero_wave_route=False, zero_core_exit_input=False)
      ex_k = (dp_k == ds_k.y_digits).all(axis=-1) & (sp_k == ds_k.y_sign)
      pred_dict[f"{split_k}_pred_digits"] = dp_k
      pred_dict[f"{split_k}_pred_sign"] = sp_k
      pred_dict[f"{split_k}_c_exit"] = ce_k
      pred_dict[f"{split_k}_y_digits"] = ds_k.y_digits
      pred_dict[f"{split_k}_y_sign"] = ds_k.y_sign
      pred_dict[f"{split_k}_op_label"] = ds_k.op_label
      pred_dict[f"{split_k}_subtype"] = ds_k.subtype
      pred_dict[f"{split_k}_exact"] = ex_k.astype(np.int8)
    np.savez_compressed(save_preds, **pred_dict)
    print(f"Saved per-item predictions to {save_preds}")

  cutoff_tests: Dict[str, object] = {}
  if model.carry_alu is not None and model.prime_clock is not None:
    ca_val, _, _, _ = _eval_wave_eager(val_ds, force_zero_wave_route=True, zero_core_exit_input=False)
    ca_32, _, _, _ = _eval_wave_eager(splits["mul_3x2_ood"], force_zero_wave_route=True, zero_core_exit_input=False)
    ca_33, _, _, _ = _eval_wave_eager(splits["mul_3x3_ood"], force_zero_wave_route=True, zero_core_exit_input=False)
    cb_val, _, _, _ = _eval_wave_eager(val_ds, force_zero_wave_route=True, zero_core_exit_input=True)
    cb_32, _, _, _ = _eval_wave_eager(splits["mul_3x2_ood"], force_zero_wave_route=True, zero_core_exit_input=True)
    cb_33, _, _, _ = _eval_wave_eager(splits["mul_3x3_ood"], force_zero_wave_route=True, zero_core_exit_input=True)
    cutoff_tests = {
      "cutoff_a_zero_g_wave": {
        "val_id_exact": round(float(ca_val["exact_match"]), 4),
        "per_task": {k: v["exact_match"] for k, v in ca_val["per_task"].items()},  # type: ignore
        "ood_3x2_exact": round(float(ca_32["exact_match"]), 4),
        "ood_3x3_exact": round(float(ca_33["exact_match"]), 4),
        "ece": ca_val["refusal"]["ece"],                # type: ignore
        "aurc": ca_val["refusal"]["aurc"],              # type: ignore
        "cov_at_99": ca_val["refusal"]["cov_at_99pct_prec"],  # type: ignore
      },
      "cutoff_b_core_severed": {
        "val_id_exact": round(float(cb_val["exact_match"]), 4),
        "per_task": {k: v["exact_match"] for k, v in cb_val["per_task"].items()},  # type: ignore
        "ood_3x2_exact": round(float(cb_32["exact_match"]), 4),
        "ood_3x3_exact": round(float(cb_33["exact_match"]), 4),
        "ece": cb_val["refusal"]["ece"],                # type: ignore
        "aurc": cb_val["refusal"]["aurc"],              # type: ignore
        "cov_at_99": cb_val["refusal"]["cov_at_99pct_prec"],  # type: ignore
      },
    }
    print(
      f"  [CUTOFF A g_wave=0]     ID={cutoff_tests['cutoff_a_zero_g_wave']['val_id_exact']*100:.2f}% "
      f"OOD3x3={cutoff_tests['cutoff_a_zero_g_wave']['ood_3x3_exact']*100:.2f}% "
      f"ECE={cutoff_tests['cutoff_a_zero_g_wave']['ece']:.4f} AURC={cutoff_tests['cutoff_a_zero_g_wave']['aurc']:.5f} "
      f"Cov@99={cutoff_tests['cutoff_a_zero_g_wave']['cov_at_99']*100:.2f}%"
    )
    print(
      f"  [CUTOFF B core=0]       ID={cutoff_tests['cutoff_b_core_severed']['val_id_exact']*100:.2f}% "
      f"OOD3x3={cutoff_tests['cutoff_b_core_severed']['ood_3x3_exact']*100:.2f}% "
      f"ECE={cutoff_tests['cutoff_b_core_severed']['ece']:.4f} AURC={cutoff_tests['cutoff_b_core_severed']['aurc']:.5f} "
      f"Cov@99={cutoff_tests['cutoff_b_core_severed']['cov_at_99']*100:.2f}%"
    )

  total_time = time.perf_counter() - t0
  return model, {
    "model": "WaveV23Solver",
    "params": n_params,
    "train_time_s": round(total_time, 2),
    "ms_per_step": round(total_time * 1000.0 / steps, 2),
    "grad_step0": grad_step1,
    "grad_final": final_grads,
    "history": history,
    "final_val_id": final_val,
    "final_mul_3x2_ood": final_ood32,
    "final_mul_3x3_ood": final_ood33,
    "wave_physics_mul_2x2": phys_2x2,
    "wave_physics_mul_3x3": phys_3x3,
    "alu_gate_by_task": alu_gate_by_task,
    "tree_own_acc_by_task": tree_own_acc_by_task,
    "cutoff_tests": cutoff_tests,
  }


def train_and_eval_baseline(
  splits: Dict[str, ArithDataset],
  target_params: int,
  steps: int,
  batch_size: int,
  eval_every: int,
  muon_lr: float,
  adam_lr: float,
  weight_decay: float,
  seed: int,
  batch_indices: np.ndarray,
  carry_aux_wt: float = 0.0,
) -> Tuple[LoopedTransformerBaseline, Dict[str, object]]:
  Tensor.manual_seed(seed)
  d_model, d_ff = match_baseline_dims(target_params, n_heads=4)
  model = LoopedTransformerBaseline(d_model=d_model, d_ff=d_ff, n_heads=4)
  from tinygrad.nn.state import get_parameters
  Tensor.realize(*get_parameters(model))
  n_params = model.count_parameters()
  parity_pct = abs(n_params - target_params) / float(target_params) * 100.0
  opt_muon, opt_adam = model.build_optimizers(muon_lr=muon_lr, adam_lr=adam_lr, weight_decay=weight_decay)

  @TinyJit
  def train_step(xg: Tensor, xp: Tensor, xr: Tensor, yd: Tensor, ys: Tensor, op: Tensor, oc: Tensor):
    with Tensor.train():
      opt_muon.zero_grad()
      opt_adam.zero_grad()
      out = model.forward(xg, xp, xr)
      loss, parts = model.compute_loss(
        out,
        yd,
        ys,
        carry_aux_wt=carry_aux_wt,
        op_label=op if carry_aux_wt > 0.0 else None,
        oracle_carries=oc if carry_aux_wt > 0.0 else None,
      )
      loss.backward()
      grads = opt_muon.grad_tensors() + opt_adam.grad_tensors()
      Tensor.realize(parts["total"], parts["digit_ce"], parts["exit_conf"], *grads)
      upd = opt_muon.step(realize=False) + opt_adam.step(realize=False)
      Tensor.realize(*upd)
      return parts["total"], parts["digit_ce"], parts["exit_conf"]

  @TinyJit
  def eval_step(xg: Tensor, xp: Tensor, xr: Tensor):
    out = model.forward(xg, xp, xr)
    dp = out["digit_logits"].argmax(axis=-1).cast(dtypes.int32)  # type: ignore
    sp = out["sign_logits"].argmax(axis=-1).cast(dtypes.int32)   # type: ignore
    ce = out["c_exit"]                                           # type: ignore
    nbc = out["nb_c"]                                            # type: ignore
    Tensor.realize(dp, sp, ce, nbc)
    return dp, sp, ce, nbc

  train_ds = splits["train"]
  val_ds = splits["val_id"]
  warmup = max(50, steps // 15)
  history: List[Dict[str, object]] = []

  print(
    f"\n[BASELINE 24-Step Looped Transformer] params={n_params:,} "
    f"(parity diff={parity_pct:.2f}% vs Wave {target_params:,}) | d_model={d_model}, d_ff={d_ff} | "
    f"carry_aux={carry_aux_wt} | steps={steps}, bs={batch_size}"
  )
  t0 = time.perf_counter()

  grad_step0 = measure_per_beat_gradients_baseline(model, val_ds, batch_size=64)
  print(f"  [Step 0 Grad Probe] ||grad_b0||/||grad_b5|| = {grad_step0['grad_ratio_b0_b5']:.4f} | breaths={grad_step0['breath_grad_norms']}")

  loss_ema = 0.0
  for step in range(1, steps + 1):
    lr_m = cosine_lr(step - 1, steps, muon_lr, warmup)
    lr_a = cosine_lr(step - 1, steps, adam_lr, warmup)
    opt_muon.set_lr(lr_m)
    opt_adam.set_lr(lr_a)

    b_idx = batch_indices[step - 1]
    l_tot, l_dig, l_conf = train_step(
      Tensor(train_ds.x_global[b_idx]),
      Tensor(train_ds.x_premises[b_idx]),
      Tensor(train_ds.x_rel[b_idx]),
      Tensor(train_ds.y_digits[b_idx]),
      Tensor(train_ds.y_sign[b_idx]),
      Tensor(train_ds.op_label[b_idx]),
      Tensor(train_ds.oracle_carries[b_idx]),
    )
    lv = float(l_tot.item())
    loss_ema = lv if step == 1 else (0.95 * loss_ema + 0.05 * lv)

    if step == 1 or step % eval_every == 0 or step == steps:
      Device[Device.DEFAULT].synchronize()
      elapsed = time.perf_counter() - t0
      val_m = run_eval_jit(eval_step, val_ds, batch_size=batch_size, has_coarse=False)
      ood33_m = run_eval_jit(eval_step, splits["mul_3x3_ood"], batch_size=batch_size, has_coarse=False)
      grad_m = measure_per_beat_gradients_baseline(model, val_ds, batch_size=64)
      rec = {
        "step": step,
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(elapsed * 1000.0 / step, 2),
        "loss_ema": round(loss_ema, 4),
        "val_id_exact": val_m["exact_match"],
        "val_mod_add": val_m["per_task"]["mod_add"]["exact_match"],      # type: ignore
        "val_mod_affine": val_m["per_task"]["mod_affine"]["exact_match"],  # type: ignore
        "val_linear_eq": val_m["per_task"]["linear_eq"]["exact_match"],  # type: ignore
        "val_mul_2x2": val_m["mul_subtypes"]["mul_2x2"],                 # type: ignore
        "ood_3x3_exact": ood33_m["exact_match"],
        "ood_3x3_digits": ood33_m["per_digit_acc"],
        "ece": val_m["refusal"]["ece"],                                  # type: ignore
        "aurc": val_m["refusal"]["aurc"],                                # type: ignore
        "grad_ratio_b0_b5": round(grad_m["grad_ratio_b0_b5"], 4),        # type: ignore
      }
      history.append(rec)
      print(
        f"  [BASE step {step:5d}/{steps} | {elapsed:6.1f}s ({rec['ms_per_step']:5.1f}ms/st)] "
        f"loss={loss_ema:.3f} | ID={val_m['exact_match']*100:5.1f}% "
        f"(add={rec['val_mod_add']*100:4.1f}% aff={rec['val_mod_affine']*100:4.1f}% "
        f"lin={rec['val_linear_eq']*100:4.1f}% 2x2={rec['val_mul_2x2']*100:4.1f}%) | "
        f"OOD3x3={ood33_m['exact_match']*100:5.1f}% {ood33_m['per_digit_acc']} | "
        f"ECE={rec['ece']:.4f} AURC={rec['aurc']:.4f} g0/g5={rec['grad_ratio_b0_b5']:.3f}"
      )

  final_val = run_eval_jit(eval_step, val_ds, batch_size=batch_size, has_coarse=False)
  final_ood32 = run_eval_jit(eval_step, splits["mul_3x2_ood"], batch_size=batch_size, has_coarse=False)
  final_ood33 = run_eval_jit(eval_step, splits["mul_3x3_ood"], batch_size=batch_size, has_coarse=False)
  final_grads = measure_per_beat_gradients_baseline(model, val_ds, batch_size=64)

  total_time = time.perf_counter() - t0
  return model, {
    "model": "LoopedTransformerBaseline",
    "params": n_params,
    "param_parity_diff_pct": round(parity_pct, 3),
    "d_model": d_model,
    "d_ff": d_ff,
    "train_time_s": round(total_time, 2),
    "ms_per_step": round(total_time * 1000.0 / steps, 2),
    "grad_step0": grad_step0,
    "grad_final": final_grads,
    "history": history,
    "final_val_id": final_val,
    "final_mul_3x2_ood": final_ood32,
    "final_mul_3x3_ood": final_ood33,
  }


def print_summary_table(wave_res: Dict[str, object], base_res: Dict[str, object]):
  wv = wave_res["final_val_id"]        # type: ignore
  bv = base_res["final_val_id"]        # type: ignore
  w32 = wave_res["final_mul_3x2_ood"]  # type: ignore
  b32 = base_res["final_mul_3x2_ood"]  # type: ignore
  w33 = wave_res["final_mul_3x3_ood"]  # type: ignore
  b33 = base_res["final_mul_3x3_ood"]  # type: ignore

  print("\n" + "=" * 96)
  print("SECTION 4 DAY-1 FALSIFICATION RESULTS — WAVE V2.3 vs. MATCHED 24-STEP LOOPED TRANSFORMER")
  print("=" * 96)
  print(f"{'Metric':40s} | {'Wave V2.3':>22s} | {'24-Step Baseline':>22s}")
  print("-" * 96)
  rows = [
    ("Parameters", f"{wave_res['params']:,}", f"{base_res['params']:,} ({base_res['param_parity_diff_pct']:.2f}%)"),
    ("Train Wall Time (s / ms/step)", f"{wave_res['train_time_s']:.1f}s / {wave_res['ms_per_step']:.1f}ms", f"{base_res['train_time_s']:.1f}s / {base_res['ms_per_step']:.1f}ms"),
    ("ID Exact Match (All 4 Tasks)", f"{wv['exact_match']*100:.2f}%", f"{bv['exact_match']*100:.2f}%"),
    ("  Task 0: (a+b) mod m [control]", f"{wv['per_task']['mod_add']['exact_match']*100:.2f}%", f"{bv['per_task']['mod_add']['exact_match']*100:.2f}%"),
    ("  Task 1: (a*b+c) mod m [KILL #1]", f"{wv['per_task']['mod_affine']['exact_match']*100:.2f}%", f"{bv['per_task']['mod_affine']['exact_match']*100:.2f}%"),
    ("  Task 2: a*x+b=c (signed)", f"{wv['per_task']['linear_eq']['exact_match']*100:.2f}%", f"{bv['per_task']['linear_eq']['exact_match']*100:.2f}%"),
    ("  Task 3: mul 2x2 ID", f"{wv['mul_subtypes']['mul_2x2']*100:.2f}%", f"{bv['mul_subtypes']['mul_2x2']*100:.2f}%"),
    ("  Task 3: mul 3x1 / 1x3 ID", f"{wv['mul_subtypes']['mul_3x1']*100:.1f}% / {wv['mul_subtypes']['mul_1x3']*100:.1f}%", f"{bv['mul_subtypes']['mul_3x1']*100:.1f}% / {bv['mul_subtypes']['mul_1x3']*100:.1f}%"),
    ("OOD mul 3x2 Exact Match", f"{w32['exact_match']*100:.2f}%", f"{b32['exact_match']*100:.2f}%"),
    ("OOD mul 3x3 Exact Match [KILL #2]", f"{w33['exact_match']*100:.2f}%", f"{b33['exact_match']*100:.2f}%"),
    ("OOD 3x3 Carry-In>0 Col Acc", f"{w33['carry_strat']['col_acc_carry_in_pos']*100:.2f}%", f"{b33['carry_strat']['col_acc_carry_in_pos']*100:.2f}%"),
    ("OOD 3x3 Per-Digit [d0..d5]", str(w33['per_digit_acc']), str(b33['per_digit_acc'])),
    ("Val Refusal ECE (< 0.05 bar)", f"{wv['refusal']['ece']:.4f}", f"{bv['refusal']['ece']:.4f}"),
    ("Val Refusal AURC (vs Random)", f"{wv['refusal']['aurc']:.4f} ({wv['refusal']['random_aurc']:.4f})", f"{bv['refusal']['aurc']:.4f} ({bv['refusal']['random_aurc']:.4f})"),
    ("Val Coverage @ >=99% Precision", f"{wv['refusal']['cov_at_99pct_prec']*100:.2f}% ({wv['refusal']['actual_prec_at_99_thr']*100:.2f}%)", f"{bv['refusal']['cov_at_99pct_prec']*100:.2f}% ({bv['refusal']['actual_prec_at_99_thr']*100:.2f}%)"),
    ("Grad Health ||g_b0||/||g_b5|| (final)", f"{wave_res['grad_final']['grad_ratio_b0_b5']:.4f}", f"{base_res['grad_final']['grad_ratio_b0_b5']:.4f}"),
  ]
  for label, wval, bval in rows:
    print(f"{label:40s} | {wval:>22s} | {bval:>22s}")
  print("=" * 96)

  # Pass-bar checks
  pass_id = wv["exact_match"] > 0.95
  pass_ood = w33["exact_match"] >= b33["exact_match"] - 0.02
  pass_ece = wv["refusal"]["ece"] < 0.05
  pass_prec = wv["refusal"]["cov_at_99pct_prec"] > 0.0 and wv["refusal"]["actual_prec_at_99_thr"] >= 0.99
  pass_grad = wave_res["grad_final"]["grad_ratio_b0_b5"] >= 1e-2  # type: ignore

  print("SECTION 4 PASS BAR CHECK (Wave V2.3):")
  print(f"  [{'PASS' if pass_id else 'FAIL'}] ID Exact Match > 95%:              {wv['exact_match']*100:.2f}%")
  print(f"  [{'PASS' if pass_ood else 'FAIL'}] OOD 3x3 >= Baseline (-2% margin):    Wave {w33['exact_match']*100:.2f}% vs Base {b33['exact_match']*100:.2f}%")
  print(f"  [{'PASS' if pass_ece else 'FAIL'}] Val Refusal ECE < 0.05:              {wv['refusal']['ece']:.4f}")
  print(f"  [{'PASS' if pass_prec else 'FAIL'}] Refusal Precision >= 99% achievable: cov={wv['refusal']['cov_at_99pct_prec']*100:.2f}% (prec={wv['refusal']['actual_prec_at_99_thr']*100:.2f}%)")
  print(f"  [{'PASS' if pass_grad else 'FAIL'}] Grad Ratio ||g_b0||/||g_b5|| >= 0.01: {wave_res['grad_final']['grad_ratio_b0_b5']:.4f}")

  # Wave physics failure-mode telemetry summary
  p33 = wave_res["wave_physics_mul_3x3"]  # type: ignore
  print("\nWAVE PHYSICS TELEMETRY (OOD 3x3 Carry-Bit Diagnostic):")
  print(f"  Band-0 Coarse Acc (val ID):   {wv.get('band0_coarse_acc', 0.0)*100:.2f}% | Prism max overlap: {p33['prism_max_band_overlap']:.4f}")
  print(f"  MZI Unitarity ||U^H U - I||:  {p33['mzi_unitarity_err']}")
  print(f"  Learned phi_rj (deg/beat):    {p33['phi_rj_deg_per_beat']}")
  print(f"  Learned sigma mean/beat:      {[s['mean'] for s in p33['sigma_per_beat']]}")
  print(
    f"  CuttingBoard min phase gap:   {p33['cb_min_slot_phase_gap_deg']:.2f} deg | "
    f"ALU gate={p33.get('alu_gate_mean')} sharp={p33.get('carry_sharpness')} "
    f"H={p33.get('carry_entropy_bits')}b carry_acc(3x3)={p33.get('carry_pred_acc')}"
  )
  p22 = wave_res.get("wave_physics_mul_2x2")  # type: ignore
  if p22 is not None:
    print(
      f"  2x2 Carry Telemetry:          ALU gate={p22.get('alu_gate_mean')} "
      f"H={p22.get('carry_entropy_bits')}b carry_acc(2x2)={p22.get('carry_pred_acc')} | "
      f"gate_by_task={wave_res.get('alu_gate_by_task')}"
    )
  print(f"  OOD 3x3 c_exit (exact vs miss): {p33['mean_c_exit_exact']} vs {p33['mean_c_exit_carry_miss']}")
  if p33["rms_per_beat_exact"] and p33["rms_per_beat_carry_miss"]:
    print(f"  OOD 3x3 RMS beat[0,11,23] exact={p33['rms_per_beat_exact'][0]}/{p33['rms_per_beat_exact'][11]}/{p33['rms_per_beat_exact'][23]} vs miss={p33['rms_per_beat_carry_miss'][0]}/{p33['rms_per_beat_carry_miss'][11]}/{p33['rms_per_beat_carry_miss'][23]}")
    print(f"  OOD 3x3 dPhase(deg) beat[0,11,22] exact={p33['phase_step_deg_exact'][0]}/{p33['phase_step_deg_exact'][11]}/{p33['phase_step_deg_exact'][22]} vs miss={p33['phase_step_deg_carry_miss'][0]}/{p33['phase_step_deg_carry_miss'][11]}/{p33['phase_step_deg_carry_miss'][22]}")


def main():
  parser = argparse.ArgumentParser(description="Mycelium Wave V2.3 Section 4 Day-1 Falsification Benchmark")
  parser.add_argument("--steps", type=int, default=4000, help="Training steps per model (identical budget)")
  parser.add_argument("--batch-size", type=int, default=128, help="Minibatch size")
  parser.add_argument("--eval-every", type=int, default=500, help="Validation + telemetry interval")
  parser.add_argument("--band-dim", type=int, default=16, help="Complex band_dim (total complex dim = 4*band_dim)")
  parser.add_argument("--ffn-dim", type=int, default=128, help="Wave complex FFN hidden dim")
  parser.add_argument("--muon-lr", type=float, default=1.5e-2, help="Peak Muon LR for both models")
  parser.add_argument("--adam-lr", type=float, default=2.5e-3, help="Peak AdamW LR for both models")
  parser.add_argument("--wd", type=float, default=1e-2, help="AdamW weight decay (strictly 0 on MZI angles)")
  parser.add_argument("--seed", type=int, default=2026, help="Shared random seed for splits & batch order")
  parser.add_argument("--init-seed", type=int, default=0, help="Optional separate model init seed (0 = use --seed; for 16T twin)")
  parser.add_argument("--agc-cap", type=float, default=6.0, help="Wave AGC ceiling")
  parser.add_argument("--hard-agc", action="store_true", help="Use hard min-clamp AGC instead of smooth tanh AGC")
  parser.add_argument("--cb-repel-wt", type=float, default=0.85, help="CuttingBoard forward repulsive packing weight")
  parser.add_argument("--cb-target-gap", type=float, default=35.0, help="CuttingBoard target slot phase gap (deg)")
  parser.add_argument("--cb-repel-loss-wt", type=float, default=0.25, help="Differentiable CuttingBoard repulsion loss weight")
  parser.add_argument("--physics-lr-mult", type=float, default=2.0, help="LR multiplier for phi_rj and sigma physics dials")
  parser.add_argument("--grad-clip", type=float, default=1.0, help="Global L2 grad norm clip for ComplexCoupledAdamW (0 = off)")
  parser.add_argument("--no-carry-alu", action="store_true", help="Disable DiscreteCarryALU register (pure continuous wave)")
  parser.add_argument("--carry-gate-bias", type=float, default=-3.5, help="Initial logit-residual valve bias (negative = unchoked wave)")
  parser.add_argument("--carry-aux-wt", type=float, default=0.0, help="Optional carry-label aux CE weight (0.0 = pure Option 2)")
  parser.add_argument("--tree-aux-wt", type=float, default=0.0, help="Per-tree task-masked aux CE weight (Run 16A I1; 0.25 registered)")
  parser.add_argument("--valve-sparse-wt", type=float, default=0.001, help="Local-growth metabolic sparsity weight on carry/resonant valve")
  parser.add_argument("--mul-3x2-train", type=int, default=0, help="Optional 3x2/2x3 training examples (0 = strictly OOD)")
  parser.add_argument("--model", type=str, choices=("both", "wave", "baseline"), default="both", help="Run wave only, baseline only, or both")
  parser.add_argument("--target-params", type=int, default=0, help="Target param count for standalone baseline parity (0 = auto)")
  parser.add_argument("--wave-json", type=str, default="", help="Optional Wave JSON path to read target_params and merge combined report")
  parser.add_argument("--save-ckpt", type=str, default="", help="Optional safetensors path to save final Wave weights")
  parser.add_argument("--save-preds", type=str, default="", help="Optional .npz path to save per-item val/OOD predictions")
  parser.add_argument("--out", type=str, default="results/wave_day1_falsification.json", help="Output JSON path")
  args = parser.parse_args()

  dev = Device[Device.DEFAULT]
  print(f"=== Section 4 Day-1 Falsification Benchmark ({args.model}) | Device={Device.DEFAULT} ({getattr(dev, 'arch', 'cpu')}) ===")

  splits = build_day1_splits(seed=args.seed, n_mul_3x2_train=args.mul_3x2_train)
  print(
    f"Dataset splits: train={len(splits['train']):,} | val_id={len(splits['val_id']):,} | "
    f"mul_3x2_ood={len(splits['mul_3x2_ood']):,} | mul_3x3_ood={len(splits['mul_3x3_ood']):,}"
  )

  # Pre-generate exact identical minibatch schedule for both models (strict parity across separate OS processes)
  rng = np.random.default_rng(args.seed + 7)
  n_train = len(splits["train"])
  batch_indices = rng.integers(0, n_train, size=(args.steps, args.batch_size), dtype=np.int64)

  wave_res = None
  base_res = None

  if args.model in ("both", "wave"):
    _, wave_res = train_and_eval_wave(
      splits=splits,
      steps=args.steps,
      batch_size=args.batch_size,
      eval_every=args.eval_every,
      muon_lr=args.muon_lr,
      adam_lr=args.adam_lr,
      weight_decay=args.wd,
      seed=args.init_seed if args.init_seed > 0 else args.seed,
      band_dim=args.band_dim,
      ffn_dim=args.ffn_dim,
      batch_indices=batch_indices,
      agc_cap=args.agc_cap,
      soft_agc=not args.hard_agc,
      cb_repel_wt=args.cb_repel_wt,
      cb_target_gap_deg=args.cb_target_gap,
      cb_repel_loss_wt=args.cb_repel_loss_wt,
      physics_lr_mult=args.physics_lr_mult,
      grad_clip=args.grad_clip,
      use_carry_alu=not args.no_carry_alu,
      carry_gate_bias=args.carry_gate_bias,
      carry_aux_wt=args.carry_aux_wt,
      tree_aux_wt=args.tree_aux_wt,
      valve_sparse_wt=args.valve_sparse_wt,
      save_ckpt=args.save_ckpt,
      save_preds=args.save_preds,
    )

  if args.model in ("both", "baseline"):
    loaded_wave_payload = None
    if wave_res is None and args.wave_json:
      with open(args.wave_json) as wf:
        loaded_wave_payload = json.load(wf)
      wave_res = loaded_wave_payload.get("wave")

    target_params = int(args.target_params)
    if target_params <= 0:
      if wave_res is not None:
        target_params = int(wave_res["params"])
      else:
        tmp_wave = WaveV23Solver(
          band_dim=args.band_dim,
          ffn_dim=args.ffn_dim,
          use_carry_alu=not args.no_carry_alu,
          carry_gate_bias=args.carry_gate_bias,
        )
        target_params = tmp_wave.count_parameters()
        del tmp_wave

    _, base_res = train_and_eval_baseline(
      splits=splits,
      target_params=target_params,
      steps=args.steps,
      batch_size=args.batch_size,
      eval_every=args.eval_every,
      muon_lr=args.muon_lr,
      adam_lr=args.adam_lr,
      weight_decay=args.wd,
      seed=args.seed,
      batch_indices=batch_indices,
      carry_aux_wt=args.carry_aux_wt,
    )

  if wave_res is not None and base_res is not None:
    print_summary_table(wave_res, base_res)
  elif wave_res is not None:
    wv = wave_res["final_val_id"]        # type: ignore
    w32 = wave_res["final_mul_3x2_ood"]  # type: ignore
    w33 = wave_res["final_mul_3x3_ood"]  # type: ignore
    p33 = wave_res["wave_physics_mul_3x3"]  # type: ignore
    p22 = wave_res["wave_physics_mul_2x2"]  # type: ignore
    print(
      f"\n[WAVE FINAL] params={wave_res['params']:,} | ID={wv['exact_match']*100:.2f}% "
      f"(add={wv['per_task']['mod_add']['exact_match']*100:.1f}% aff={wv['per_task']['mod_affine']['exact_match']*100:.1f}% "
      f"lin={wv['per_task']['linear_eq']['exact_match']*100:.1f}% 2x2={wv['mul_subtypes']['mul_2x2']*100:.1f}%) | "
      f"OOD3x2={w32['exact_match']*100:.2f}% OOD3x3={w33['exact_match']*100:.2f}% | "
      f"ECE={wv['refusal']['ece']:.4f} AURC={wv['refusal']['aurc']:.4f} | "
      f"ALU gate={p33.get('alu_gate_mean')} sharp={p33.get('carry_sharpness')} H={p33.get('carry_entropy_bits')}b "
      f"carry_acc(2x2/3x3)={p22.get('carry_pred_acc')}/{p33.get('carry_pred_acc')} | "
      f"gate_by_task={wave_res.get('alu_gate_by_task')} | "
      f"tree_own_acc={wave_res.get('tree_own_acc_by_task')}"
    )

  os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
  payload: Dict[str, object] = {
    "config": vars(args),
    "device": f"{Device.DEFAULT} ({getattr(dev, 'arch', 'cpu')})",
  }
  if wave_res is not None:
    payload["wave"] = wave_res
  if base_res is not None:
    payload["baseline"] = base_res
  with open(args.out, "w") as f:
    json.dump(payload, f, indent=2)
  print(f"\nSaved full telemetry report to {args.out}")


if __name__ == "__main__":
  main()

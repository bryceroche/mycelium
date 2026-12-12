"""Mycelium Wave V3 Step 2 Falsification Runner (docs/V3_STEP2_PREREG.md).

Clean-process R9700 runner (always run each GPU arm in its own OS process):
  1. DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step2.py --arm prep_step1
  2. DEV=CPU     PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step2.py --arm e1_ind
  3. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step2.py --arm S2_A --seed 2026
  4. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step2.py --arm S2_A --seed 2027
  5. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step2.py --arm S2_B --seed 2026
  6. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step2.py --arm S2_B --seed 2027
  7. DEV=CPU     PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step2.py --arm merge
"""
from __future__ import annotations
import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_parameters, get_state_dict

from mycelium.wave.exit_gate import compute_ece, evaluate_refusal_gate
from mycelium.wave_v3.value_space import ConceptSimplex
from mycelium.wave_v3.operators import HouseholderTransformTree, OperatorSpec, compute_nursery_loss
from mycelium.wave_v3.bus import (
  FrozenStep1Executor,
  run_e1_engineering_checks,
  run_induction_enumeration_ceiling,
)
from mycelium.wave_v3.deduction_data import build_step2_splits
from mycelium.wave_v3.romeo_juliet import (
  FlatAnswerBaseline,
  RomeoBinder,
  evaluate_flat_baseline,
  evaluate_romeo_juliet_panel,
  max_coverage_at_precision,
)
from scripts.run_wave_v3_step1 import build_atomic_split

RESULTS_DIR = Path("results")
FROZEN_MATS_PATH = RESULTS_DIR / "wave_v3_step1_frozen_mats_2027.npy"


def _cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int = 200) -> float:
  if step < warmup:
    return lr_max * float(step + 1) / float(max(1, warmup))
  prog = float(step - warmup) / float(max(1, total_steps - warmup))
  return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def run_prep_step1(steps: int = 6000, seed: int = 2027) -> None:
  """Train Step-1 HouseholderTransformTree once, verify B1 & unitarity, and freeze matrices for Step 2."""
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  t0 = time.perf_counter()
  spec = OperatorSpec(23)
  simplex = ConceptSimplex(23)
  Tensor.manual_seed(seed)

  y_targets, train_mask_np, val_mask_np = build_atomic_split(spec, train_frac=0.70, seed=seed)
  model = HouseholderTransformTree(spec)
  params = get_parameters(model)
  Tensor.realize(*params)
  opt = AdamW(params, lr=1e-2, weight_decay=0.0)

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
      out_all, mats = model.apply_all_to_centroids(simplex, hard_parity=False)
      logits = simplex.logits(out_all, beta=12.0)
      nll = -(logits.log_softmax(axis=-1) * y_oh_t).sum(axis=-1)
      ce_loss = (nll * tr_mask_t).sum() / tr_denom
      nur_loss, _ = compute_nursery_loss(model, simplex, out_all, mats, pa_oh, pm_oh, beta=12.0)
      total = ce_loss + 1.0 * nur_loss
      total.backward()
      opt.step()
      Tensor.realize(total, ce_loss, nur_loss)
      return total, ce_loss, nur_loss

  def _sample_comm():
    pa = np.zeros((n_comm_pairs, 2, spec.n_ops), dtype=np.float32)
    pm = np.zeros((n_comm_pairs, 2, spec.n_ops), dtype=np.float32)
    a_i = rng_pair.integers(0, spec.p, size=(n_comm_pairs, 2))
    m_i = rng_pair.integers(spec.p, 2 * spec.p - 1, size=(n_comm_pairs, 2))
    idx = np.arange(n_comm_pairs)
    pa[idx, 0, a_i[:, 0]] = 1.0
    pa[idx, 1, a_i[:, 1]] = 1.0
    pm[idx, 0, m_i[:, 0]] = 1.0
    pm[idx, 1, m_i[:, 1]] = 1.0
    return pa, pm

  print(f"[prep_step1] Training frozen Step-1 HouseholderTransformTree (seed={seed}, steps={steps}, dev={Device.DEFAULT})...", flush=True)
  lr = 1e-2
  for step in range(1, steps + 1):
    cur_lr = lr * 0.05 + 0.5 * (lr - lr * 0.05) * (1.0 + math.cos(math.pi * step / steps))
    opt.lr.assign(Tensor([cur_lr], dtype=dtypes.float32)).realize()
    pa, pm = _sample_comm()
    tot, ce, nur = train_step(Tensor(pa), Tensor(pm))
    if step % 1500 == 0 or step == steps:
      print(f"  step {step:4d}/{steps} | tot={float(tot.numpy()):.5f} ce={float(ce.numpy()):.5f} nur={float(nur.numpy()):.5f}", flush=True)

  mats_np = model.all_matrices(hard_parity=True).numpy().astype(np.float32)
  # Verify held-out 1-hop accuracy & unitarity
  eye = np.eye(simplex.dim, dtype=np.float32)
  orth_errs = [float(np.linalg.norm(mats_np[op].T @ mats_np[op] - eye)) for op in range(spec.n_ops)]
  max_orth_err = max(orth_errs)

  out_eval = np.einsum("oij,xj->oxi", mats_np, simplex.phi_np)
  preds = simplex.unsnapped_decode_np(out_eval)
  b1_heldout = float(((preds == y_targets) * val_mask_np).sum() / val_mask_np.sum())
  all_acc = float((preds == y_targets).mean())
  dt = time.perf_counter() - t0

  print(f"[prep_step1] DONE in {dt:.1f}s | B1_heldout={b1_heldout:.4f} | all_ops={all_acc:.4f} | max_orth_err={max_orth_err:.2e}", flush=True)
  assert b1_heldout >= 0.995, f"Step-1 frozen matrices failed B1 bar: {b1_heldout}"
  assert max_orth_err < 1e-4, f"Step-1 frozen matrices failed unitarity bar: {max_orth_err}"

  np.save(FROZEN_MATS_PATH, mats_np)
  meta = {
    "seed": seed,
    "steps": steps,
    "b1_heldout": round(b1_heldout, 5),
    "all_ops_acc": round(all_acc, 5),
    "max_orth_err": float(max_orth_err),
    "seconds": round(dt, 1),
    "path": str(FROZEN_MATS_PATH),
  }
  (RESULTS_DIR / "wave_v3_step1_frozen_meta.json").write_text(json.dumps(meta, indent=2))


def run_e1_ind() -> None:
  """Run E1a/E1b equal-width engineering checks and S2-Ind exhaustive enumeration ceiling."""
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  simplex = ConceptSimplex(23)
  e1 = run_e1_engineering_checks(simplex, n_samples=2000, seed=777)
  ind = run_induction_enumeration_ceiling(n_problems=200, m_obs=6, p=23, seed=2026)
  out = {"E1": e1, "S2_Ind": ind}
  path = RESULTS_DIR / "wave_v3_step2_e1_ind.json"
  path.write_text(json.dumps(out, indent=2))
  print(json.dumps(out, indent=2), flush=True)


def run_s2_a(seed: int, steps: int = 5000, batch_size: int = 128, lr_max: float = 3e-3) -> None:
  """Train RomeoBinder (S2-A) and evaluate 5-view Juliet panel + zero-GPU S2-C cutoff using frozen Step-1 ops."""
  assert FROZEN_MATS_PATH.exists(), f"Missing frozen Step-1 matrices at {FROZEN_MATS_PATH}; run --arm prep_step1 first."
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  t0 = time.perf_counter()

  mats_np = np.load(FROZEN_MATS_PATH)
  simplex = ConceptSimplex(23)
  spec = OperatorSpec(23)
  executor = FrozenStep1Executor(simplex, spec, mats_np, d_bus=128, n_input_slots=6, bus_mode="qr_welch", bus_seed=101)

  splits = build_step2_splits(seed=seed, p=23)
  tr = splits["train"]
  n_tr = len(tr)

  Tensor.manual_seed(seed)
  model = RomeoBinder(dropout=0.1)
  params = get_parameters(model)
  Tensor.realize(*params)
  n_params = model.param_count()
  opt = AdamW(params, lr=lr_max, weight_decay=1e-4)

  @TinyJit
  def train_step(toks: Tensor, ops: Tensor, lhs: Tensor, rhs: Tensor):
    with Tensor.train():
      opt.zero_grad()
      loss = model.compute_loss(toks, ops, lhs, rhs)
      loss.backward()
      opt.step()
      Tensor.realize(loss)
      return loss

  rng_batch = np.random.default_rng(seed + 77)
  print(f"[S2_A seed={seed}] Training RomeoBinder ({n_params:,} params, steps={steps}, bs={batch_size}, dev={Device.DEFAULT})...", flush=True)
  for step in range(1, steps + 1):
    idx = rng_batch.integers(0, n_tr, size=(batch_size,))
    lr_val = _cosine_lr(step - 1, steps, lr_max=lr_max, lr_min=1e-4, warmup=200)
    opt.lr.assign(Tensor([lr_val], dtype=dtypes.float32)).realize()
    loss = train_step(
      Tensor(tr.tokens[idx, 0], dtype=dtypes.int32),
      Tensor(tr.gold_ops[idx], dtype=dtypes.int32),
      Tensor(tr.gold_lhs[idx], dtype=dtypes.int32),
      Tensor(tr.gold_rhs[idx], dtype=dtypes.int32),
    )
    if step % 1000 == 0 or step == steps:
      print(f"  step {step:4d}/{steps} | loss={float(loss.numpy()):.5f} | lr={lr_val:.5f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

  # Save checkpoint weights
  ckpt_path = RESULTS_DIR / f"wave_v3_step2_romeo_seed{seed}.npz"
  sd = get_state_dict(model)
  np.savez(ckpt_path, **{k: v.numpy() for k, v in sd.items()})

  # Final-step-only evaluation on val_id, ood_1, ood_2, ood_3 (S2-A + zero-GPU S2-C cutoff)
  eval_splits = {}
  ood_raw = {"s2a_func_ok": [], "s2a_val_ok": [], "s2a_accept5": [], "s2a_conf": [], "s2c_func_ok": [], "s2c_conf": []}
  for sp_name in ("val_id", "ood_1", "ood_2", "ood_3"):
    rep = evaluate_romeo_juliet_panel(model, splits[sp_name], executor, probe_seed=9001 + seed, batch_size=128)
    raw = rep.pop("_raw")
    eval_splits[sp_name] = rep
    if sp_name.startswith("ood_"):
      for k in ood_raw:
        ood_raw[k].append(raw[k])
    s2a = rep["S2_A"]
    s2c = rep["S2_C_single_view"]
    print(
      f"  [{sp_name:6s}] S2-A fe={s2a['func_equiv']:.4f} val={s2a['val_exact']:.4f} "
      f"5/5_prec={s2a['unanimous_5of5_precision_fe']:.4f} (cov={s2a['unanimous_5of5_coverage']:.4f}, fa={s2a['unanimous_5of5_false_accepts']}) "
      f"| S2-C fe={s2c['func_equiv']:.4f} cov@99={s2c['cov_at_99']:.4f}",
      flush=True,
    )

  # Combined OOD metrics (ood_1 + ood_2 + ood_3) for pinned bars D5 & D7
  cat = {k: np.concatenate(v, axis=0) for k, v in ood_raw.items()}
  acc5 = cat["s2a_accept5"] == 1
  n_ood = len(cat["s2a_func_ok"])
  n_acc5 = int(acc5.sum())
  ood_prec5 = float(cat["s2a_func_ok"][acc5].mean()) if n_acc5 > 0 else 0.0
  ood_cov5 = float(n_acc5 / float(n_ood))
  ood_s2a_fe = float(cat["s2a_func_ok"].mean())
  ood_s2c_fe = float(cat["s2c_func_ok"].mean())

  combined_ood = {
    "n": n_ood,
    "S2_A_func_equiv": round(ood_s2a_fe, 4),
    "S2_A_unanimous_5of5_precision_fe": round(ood_prec5, 4),
    "S2_A_unanimous_5of5_coverage": round(ood_cov5, 4),
    "S2_A_unanimous_5of5_count": n_acc5,
    "S2_A_unanimous_5of5_false_accepts": int(n_acc5 - int(cat["s2a_func_ok"][acc5].sum())),
    "S2_A_cov_at_99": round(max_coverage_at_precision(cat["s2a_conf"], cat["s2a_func_ok"], 0.99), 4),
    "S2_A_aurc": round(float(evaluate_refusal_gate(cat["s2a_conf"], cat["s2a_func_ok"])["aurc"]), 5),
    "S2_A_ece": round(compute_ece(cat["s2a_conf"], cat["s2a_func_ok"]), 4),
    "S2_C_func_equiv": round(ood_s2c_fe, 4),
    "S2_C_cov_at_99": round(max_coverage_at_precision(cat["s2c_conf"], cat["s2c_func_ok"], 0.99), 4),
    "S2_C_aurc": round(float(evaluate_refusal_gate(cat["s2c_conf"], cat["s2c_func_ok"])["aurc"]), 5),
    "S2_C_ece": round(compute_ece(cat["s2c_conf"], cat["s2c_func_ok"]), 4),
    "D7_prec_lift_pts": round((ood_prec5 - ood_s2c_fe) * 100.0, 2),
  }
  print(f"  [OOD_ALL] 5/5_prec={ood_prec5:.4f} cov={ood_cov5:.4f} | S2-C={ood_s2c_fe:.4f} | lift={combined_ood['D7_prec_lift_pts']:+.2f} pts", flush=True)

  out = {
    "arm": "S2_A",
    "seed": seed,
    "steps": steps,
    "batch_size": batch_size,
    "n_params": n_params,
    "seconds": round(time.perf_counter() - t0, 1),
    "ckpt_path": str(ckpt_path),
    "splits": eval_splits,
    "combined_ood": combined_ood,
  }
  (RESULTS_DIR / f"wave_v3_step2_S2_A_seed{seed}.json").write_text(json.dumps(out, indent=2))


def run_s2_b(seed: int, steps: int = 5000, batch_size: int = 128, lr_max: float = 3e-3) -> None:
  """Train matched-parameter FlatAnswerBaseline (S2-B) on exact same split and step budget."""
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  t0 = time.perf_counter()

  simplex = ConceptSimplex(23)
  splits = build_step2_splits(seed=seed, p=23)
  tr = splits["train"]
  n_tr = len(tr)

  Tensor.manual_seed(seed)
  model = FlatAnswerBaseline(dropout=0.1)
  params = get_parameters(model)
  Tensor.realize(*params)
  n_params = model.param_count()
  opt = AdamW(params, lr=lr_max, weight_decay=1e-4)

  @TinyJit
  def train_step(toks: Tensor, slot_waves: Tensor, gold_y: Tensor):
    with Tensor.train():
      opt.zero_grad()
      loss = model.compute_loss(toks, slot_waves, gold_y)
      loss.backward()
      opt.step()
      Tensor.realize(loss)
      return loss

  rng_batch = np.random.default_rng(seed + 77)
  print(f"[S2_B seed={seed}] Training FlatAnswerBaseline ({n_params:,} params, steps={steps}, bs={batch_size}, dev={Device.DEFAULT})...", flush=True)
  for step in range(1, steps + 1):
    idx = rng_batch.integers(0, n_tr, size=(batch_size,))
    lr_val = _cosine_lr(step - 1, steps, lr_max=lr_max, lr_min=1e-4, warmup=200)
    opt.lr.assign(Tensor([lr_val], dtype=dtypes.float32)).realize()
    loss = train_step(
      Tensor(tr.tokens[idx, 0], dtype=dtypes.int32),
      Tensor(simplex.phi_np[tr.slot_vals[idx]], dtype=dtypes.float32),
      Tensor(tr.gold_y[idx], dtype=dtypes.int32),
    )
    if step % 1000 == 0 or step == steps:
      print(f"  step {step:4d}/{steps} | loss={float(loss.numpy()):.5f} | lr={lr_val:.5f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

  eval_splits = {}
  for sp_name in ("val_id", "ood_1", "ood_2", "ood_3"):
    rep = evaluate_flat_baseline(model, splits[sp_name], simplex.phi_np, batch_size=128)
    eval_splits[sp_name] = rep
    print(f"  [{sp_name:6s}] S2-B val_v0={rep['val_exact_view0']:.4f} val_5v={rep['val_exact_5view_avg']:.4f}", flush=True)

  out = {
    "arm": "S2_B",
    "seed": seed,
    "steps": steps,
    "batch_size": batch_size,
    "n_params": n_params,
    "seconds": round(time.perf_counter() - t0, 1),
    "splits": eval_splits,
  }
  (RESULTS_DIR / f"wave_v3_step2_S2_B_seed{seed}.json").write_text(json.dumps(out, indent=2))


def run_merge(seeds: List[int]) -> None:
  """Merge all arms across both seeds and grade all 7 pinned bars (D1-D7) + kill rules."""
  e1_ind = json.loads((RESULTS_DIR / "wave_v3_step2_e1_ind.json").read_text())
  frozen_meta = json.loads((RESULTS_DIR / "wave_v3_step1_frozen_meta.json").read_text())

  per_seed = {}
  all_bars_pass = True

  for s in seeds:
    a = json.loads((RESULTS_DIR / f"wave_v3_step2_S2_A_seed{s}.json").read_text())
    b = json.loads((RESULTS_DIR / f"wave_v3_step2_S2_B_seed{s}.json").read_text())

    d1_val = a["splits"]["val_id"]["S2_A"]["func_equiv"]
    d2_val = a["splits"]["ood_1"]["S2_A"]["func_equiv"]
    d3_val = a["splits"]["ood_2"]["S2_A"]["func_equiv"]
    d4_val = a["splits"]["ood_3"]["S2_A"]["func_equiv"]
    d5_prec = a["combined_ood"]["S2_A_unanimous_5of5_precision_fe"]
    d5_cov = a["combined_ood"]["S2_A_unanimous_5of5_coverage"]

    # D6: compare S2-A value exactness vs S2-B's BEST of view0 / 5-view avg on BOTH OOD-2 & OOD-3
    b_ood2 = max(b["splits"]["ood_2"]["val_exact_view0"], b["splits"]["ood_2"]["val_exact_5view_avg"])
    b_ood3 = max(b["splits"]["ood_3"]["val_exact_view0"], b["splits"]["ood_3"]["val_exact_5view_avg"])
    a_ood2_val = a["splits"]["ood_2"]["S2_A"]["val_exact"]
    a_ood3_val = a["splits"]["ood_3"]["S2_A"]["val_exact"]
    d6_gap_ood2 = round(a_ood2_val - b_ood2, 4)
    d6_gap_ood3 = round(a_ood3_val - b_ood3, 4)

    d7_s2c = a["combined_ood"]["S2_C_func_equiv"]
    d7_lift = round(d5_prec - d7_s2c, 4)

    bars = {
      "D1_id_func_equiv": {"val": d1_val, "target": ">= 0.95", "pass": d1_val >= 0.95},
      "D2_ood1_phrasings": {"val": d2_val, "target": ">= 0.85", "pass": d2_val >= 0.85},
      "D3_ood2_slots": {"val": d3_val, "target": ">= 0.92", "pass": d3_val >= 0.92},
      "D4_ood3_op_triples": {"val": d4_val, "target": ">= 0.85", "pass": d4_val >= 0.85},
      "D5_juliet_5of5_panel": {
        "prec": d5_prec,
        "cov": d5_cov,
        "target": "prec >= 0.99 AND cov >= 0.70",
        "pass": (d5_prec >= 0.99) and (d5_cov >= 0.70),
      },
      "D6_beats_flat_S2B": {
        "gap_ood2": d6_gap_ood2,
        "gap_ood3": d6_gap_ood3,
        "s2b_ood2_best": b_ood2,
        "s2b_ood3_best": b_ood3,
        "target": ">= +0.50 on OOD-2 & OOD-3",
        "pass": (d6_gap_ood2 >= 0.50) and (d6_gap_ood3 >= 0.50),
      },
      "D7_panel_cutoff_lift": {
        "s2a_5of5_prec": d5_prec,
        "s2c_single_acc": d7_s2c,
        "lift": d7_lift,
        "target": "prec >= s2c + 0.03 AND prec >= 0.99",
        "pass": (d5_prec >= d7_s2c + 0.03) and (d5_prec >= 0.99),
      },
    }
    kills = {
      "K1_correlated_5of5_errors": d5_prec < 0.99,
      "K2_memorized_phrasings": (d1_val >= 0.95) and (d2_val < 0.85),
      "K3_flat_shortcut_leak": (b_ood2 > 0.40) or (b_ood3 > 0.40),
    }
    seed_pass = all(v["pass"] for v in bars.values())
    all_bars_pass = all_bars_pass and seed_pass
    per_seed[str(s)] = {"S2_A": a, "S2_B": b, "bars": bars, "kill_triggers": kills, "all_7_pass": seed_pass}

  merged = {
    "frozen_step1_meta": frozen_meta,
    "E1": e1_ind["E1"],
    "S2_Ind": e1_ind["S2_Ind"],
    "seeds": per_seed,
    "twinned_7of7_pass": all_bars_pass,
  }
  out_path = RESULTS_DIR / "wave_v3_step2.json"
  out_path.write_text(json.dumps(merged, indent=2))

  print("\n================ WAVE V3 STEP 2 — FINAL SCOREBOARD ================", flush=True)
  for s in seeds:
    ps = per_seed[str(s)]
    print(f"\n--- Seed {s} (Romeo={ps['S2_A']['n_params']:,} params vs Flat S2-B={ps['S2_B']['n_params']:,} params) ---", flush=True)
    for k, v in ps["bars"].items():
      status = "PASS" if v["pass"] else "FAIL"
      print(f"  [{status}] {k}: {v}", flush=True)
    print(f"  Kill triggers: {ps['kill_triggers']}", flush=True)
  print(f"\nOVERALL TWINNED 7/7 PASS: {all_bars_pass}", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--arm", required=True, choices=["prep_step1", "e1_ind", "S2_A", "S2_B", "merge"])
  ap.add_argument("--seed", type=int, default=2026)
  ap.add_argument("--steps", type=int, default=5000)
  ap.add_argument("--batch-size", type=int, default=128)
  ap.add_argument("--lr", type=float, default=3e-3)
  args = ap.parse_args()

  if args.arm == "prep_step1":
    run_prep_step1(steps=6000, seed=2027)
  elif args.arm == "e1_ind":
    run_e1_ind()
  elif args.arm == "S2_A":
    run_s2_a(seed=args.seed, steps=args.steps, batch_size=args.batch_size, lr_max=args.lr)
  elif args.arm == "S2_B":
    run_s2_b(seed=args.seed, steps=args.steps, batch_size=args.batch_size, lr_max=args.lr)
  elif args.arm == "merge":
    run_merge([2026, 2027])


if __name__ == "__main__":
  main()

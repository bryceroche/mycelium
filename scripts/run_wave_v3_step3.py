"""Mycelium Wave V3 Step 3 GSM8K Falsification Runner (docs/V3_STEP3_PREREG.md).

Clean-process R9700 runner (always run each GPU arm in its own OS process):
  1. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step3.py --arm S3_Ctrl    --seed 2026
  2. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step3.py --arm S3_Ctrl    --seed 2027
  3. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step3.py --arm S3_A       --seed 2026
  4. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step3.py --arm S3_A       --seed 2027
  5. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step3.py --arm S3_Arch    --seed 2028
  6. JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step3.py --arm S3_Scratch --seed 2026
  7. DEV=CPU           PYTHONPATH=. .venv/bin/python scripts/run_wave_v3_step3.py --arm merge
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_parameters, get_state_dict

from mycelium.wave_v3.gsm8k_mining import DEFAULT_STU_STATES_PATH, load_gsmb_splits
from mycelium.wave_v3.romeo_gsm import (
  GSM8KPointerReader,
  build_scratch_vocab,
  decode_programs_nonoracle,
  grade_single_model_predictions,
  prepare_batch_arrays,
  score_panel_a_nonoracle,
  strip_gold_for_nonoracle_eval,
)

RESULTS_DIR = Path("results")
RAW_GSM8K_TEST_TOTAL = 1319

# Banked repo reference baselines (.cache/gsm_llamafree_verdict.txt & .cache/gsm_ag_verdict.txt)
BANKED_STU_TICK = {
  "ORIG_step_all": 0.9545,
  "CFNUM_ans": 0.5555,
  "CFNAME_ans": 0.4925,
  "TEST_step_op": 0.4610,
  "TEST_step_ptr": 0.1925,
  "TEST_step_all": 0.1280,
  "TEST_ans": 0.0445,
}
BANKED_AGREE = {"prec": 0.2619, "cov": 0.0420}


def _cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int = 200) -> float:
  if step < warmup:
    return lr_max * float(step + 1) / float(max(1, warmup))
  prog = float(step - warmup) / float(max(1, total_steps - warmup))
  return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def run_train_eval_arm(
  arm: str,
  seed: int,
  steps: int = 3000,
  batch_size: int = 64,
  lr_max: float = 1e-3,
  weight_decay: float = 1e-2,
  dropout: float = 0.20,
  train_frac: float = 1.0,
  tag: str | None = None,
  eval_splits: Tuple[str, ...] = ("ORIG", "CFNUM", "CFNAME", "TEST"),
  save_ckpt: bool = True,
) -> None:
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  t0 = time.perf_counter()

  mode_map = {
    "S3_Ctrl": ("ctrl", "stu"),
    "S3_A": ("wave", "stu"),
    "S3_Arch": ("conv_wave", "stu"),
    "S3_Scratch": ("wave", "scratch"),
    "S3_Sil": ("sil", "stu"),
    "S3_SilP": ("silp", "stu"),
    "S3_SilT": ("silt", "stu"),
    "S3_PBT": ("pbt", "stu"),     # the PURE breathing transformer (docs/V3_PURE_BT_PREREG.md)
    "S3_PBT0": ("pbt0", "stu"),   # placebo: notebook packets carry no messages
    "S3_PBTR": ("pbtr", "stu"),   # the CANONICAL form: reflections, no dense matrix, + the sentence context bus
    "S3_PBTD": ("pbtd", "stu"),   # its dense twin (same context bus): what the reflections cost
  }
  mode, in_mode = mode_map[arm]

  splits = load_gsmb_splits()
  all_train = splits["TRAIN"]
  # Nested deterministic prefix subset (fixed shuffle seed=42 so 25% ⊂ 50% ⊂ 100%)
  if train_frac < 1.0:
    perm = np.random.default_rng(42).permutation(len(all_train))
    n_keep = max(batch_size, int(round(len(all_train) * train_frac)))
    train_items = [all_train[int(i)] for i in perm[:n_keep]]
  else:
    train_items = all_train
  n_tr = len(train_items)
  stu_states = np.load(DEFAULT_STU_STATES_PATH, mmap_mode="r") if in_mode == "stu" else None
  scratch_vocab = build_scratch_vocab(all_train) if in_mode == "scratch" else None

  Tensor.manual_seed(seed)
  if mode in ("pbt", "pbt0", "pbtr", "pbtd"):
    from mycelium.wave_v3.pure_bt import PureBTDecoder
    model = PureBTDecoder(mode=mode, in_mode=in_mode, dropout=dropout)
  else:
    model = GSM8KPointerReader(mode=mode, in_mode=in_mode, dropout=dropout)
  params = get_parameters(model)
  Tensor.realize(*params)
  n_params = model.param_count()
  opt = AdamW(params, lr=lr_max, weight_decay=weight_decay)

  x_dtype = dtypes.float32 if in_mode == "stu" else dtypes.int32

  @TinyJit
  def train_step(
    x_in: Tensor,
    is_num: Tensor,
    is_name: Tensor,
    pad_mask: Tensor,
    num_mask: Tensor,
    tok_ticks: Tensor,
    step_ticks: Tensor,
    prev_ops: Tensor,
    prev_certs: Tensor,
    consumed_tok: Tensor,
    consumed_step: Tensor,
    gold_ops: Tensor,
    op_mask: Tensor,
    ptr_mask: Tensor,
    valid_a: Tensor,
    valid_b: Tensor,
  ):
    with Tensor.train():
      opt.zero_grad()
      loss = model.compute_loss(
        x_in, is_num, is_name, pad_mask, num_mask, tok_ticks, step_ticks,
        prev_ops, prev_certs, consumed_tok, consumed_step,
        gold_ops, op_mask, ptr_mask, valid_a, valid_b, label_smooth=0.05,
      )
      loss.backward()
      opt.step()
      Tensor.realize(loss)
      return loss

  run_label = tag if tag else f"{arm}_seed{seed}"
  rng = np.random.default_rng(seed + 101)
  print(
    f"[{run_label}] mode={mode} in={in_mode} params={n_params:,} n_tr={n_tr} ({train_frac:.0%}) steps={steps} bs={batch_size} dev={Device.DEFAULT}",
    flush=True,
  )
  log_every = max(300, steps // 5)
  for step in range(1, steps + 1):
    idx = rng.integers(0, n_tr, size=(batch_size,))
    batch = [train_items[int(i)] for i in idx]
    arrs = prepare_batch_arrays(batch, stu_states, in_mode=in_mode, scratch_vocab=scratch_vocab, include_gold=True)
    lr_val = _cosine_lr(step - 1, steps, lr_max=lr_max, lr_min=5e-5, warmup=min(200, steps // 10))
    opt.lr.assign(Tensor([lr_val], dtype=dtypes.float32)).realize()
    loss = train_step(
      Tensor(arrs["x_in"], dtype=x_dtype),
      Tensor(arrs["is_num"], dtype=dtypes.float32),
      Tensor(arrs["is_name"], dtype=dtypes.float32),
      Tensor(arrs["pad_mask"], dtype=dtypes.float32),
      Tensor(arrs["num_mask"], dtype=dtypes.float32),
      Tensor(arrs["tok_ticks"], dtype=dtypes.float32),
      Tensor(arrs["step_ticks"], dtype=dtypes.float32),
      Tensor(arrs["prev_ops"], dtype=dtypes.int32),
      Tensor(arrs["prev_certs"], dtype=dtypes.float32),
      Tensor(arrs["consumed_tok"], dtype=dtypes.float32),
      Tensor(arrs["consumed_step"], dtype=dtypes.float32),
      Tensor(arrs["gold_ops"], dtype=dtypes.int32),
      Tensor(arrs["op_mask"], dtype=dtypes.float32),
      Tensor(arrs["ptr_mask"], dtype=dtypes.float32),
      Tensor(arrs["valid_a"], dtype=dtypes.float32),
      Tensor(arrs["valid_b"], dtype=dtypes.float32),
    )
    if step % log_every == 0 or step == steps:
      print(
        f"  step {step:4d}/{steps} | loss={float(loss.numpy()):.4f} | lr={lr_val:.5f} | elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
      )

  ckpt_path = ""
  if save_ckpt:
    cp = RESULTS_DIR / f"wave_v3_step3_{run_label}.npz"
    sd = get_state_dict(model)
    np.savez(cp, **{k: v.numpy() for k, v in sd.items()})
    ckpt_path = str(cp)

  split_metrics: Dict[str, Dict[str, object]] = {}
  test_preds_saved: List[Dict[str, object]] = []
  for sp in eval_splits:
    items = splits[sp]
    raw_items = strip_gold_for_nonoracle_eval(items)
    preds = decode_programs_nonoracle(model, raw_items, stu_states, scratch_vocab=scratch_vocab, batch_size=64)
    rep = grade_single_model_predictions(preds, items, raw_test_total=RAW_GSM8K_TEST_TOTAL if sp == "TEST" else None)
    split_metrics[sp] = rep
    if sp == "TEST":
      test_preds_saved = preds
    raw_str = f" raw_gsm8k={rep['raw_gsm8k_ans']:.4f}" if "raw_gsm8k_ans" in rep else ""
    print(
      f"  [{sp:6s}] step_op={rep['step_op']:.4f} step_ptr={rep['step_ptr']:.4f} step_all={rep['step_all']:.4f} "
      f"valid={rep['valid_exec']:.4f} ans={rep['ans']:.4f}{raw_str} aurc={rep['aurc']:.5f} ece={rep['ece']:.4f}",
      flush=True,
    )

  out = {
    "arm": arm,
    "tag": run_label,
    "mode": mode,
    "in_mode": in_mode,
    "seed": seed,
    "train_frac": train_frac,
    "n_train": n_tr,
    "steps": steps,
    "batch_size": batch_size,
    "n_params": n_params,
    "seconds": round(time.perf_counter() - t0, 1),
    "ckpt_path": ckpt_path,
    "splits": split_metrics,
    "test_preds": test_preds_saved,
  }
  (RESULTS_DIR / f"wave_v3_step3_{run_label}.json").write_text(json.dumps(out))
  print(f"[{run_label}] DONE in {out['seconds']}s", flush=True)


def run_merge() -> None:
  """Merge all arms, score SOLE pinned Panel A, compare S3-A vs S3-Ctrl, and grade G1-G7."""
  splits = load_gsmb_splits()
  test_finals = [float(it["final"]) for it in splits["TEST"]]

  def _load(arm: str, seed: int) -> Dict[str, object]:
    return json.loads((RESULTS_DIR / f"wave_v3_step3_{arm}_seed{seed}.json").read_text())

  ctrl_26, ctrl_27 = _load("S3_Ctrl", 2026), _load("S3_Ctrl", 2027)
  a_26, a_27 = _load("S3_A", 2026), _load("S3_A", 2027)
  arch_28 = _load("S3_Arch", 2028)
  scratch_26 = _load("S3_Scratch", 2026) if (RESULTS_DIR / "wave_v3_step3_S3_Scratch_seed2026.json").exists() else None

  # SOLE pinned certification bar: Panel A (S3_A 2026 + S3_A 2027 + S3_Arch 2028) on single raw TEST
  panel_a = score_panel_a_nonoracle(
    [a_26["test_preds"], a_27["test_preds"], arch_28["test_preds"]],
    test_finals,
    raw_test_total=RAW_GSM8K_TEST_TOTAL,
  )

  # Diagnostic Panel A on S3-Ctrl (2 seeds only, for comparison)
  panel_ctrl_2 = score_panel_a_nonoracle(
    [ctrl_26["test_preds"], ctrl_27["test_preds"]],
    test_finals,
    raw_test_total=RAW_GSM8K_TEST_TOTAL,
  )

  mean_a_ans = 0.5 * (a_26["splits"]["TEST"]["ans"] + a_27["splits"]["TEST"]["ans"])
  mean_a_aurc = 0.5 * (a_26["splits"]["TEST"]["aurc"] + a_27["splits"]["TEST"]["aurc"])
  mean_a_op = 0.5 * (a_26["splits"]["TEST"]["step_op"] + a_27["splits"]["TEST"]["step_op"])
  mean_a_ptr = 0.5 * (a_26["splits"]["TEST"]["step_ptr"] + a_27["splits"]["TEST"]["step_ptr"])
  mean_a_all = 0.5 * (a_26["splits"]["TEST"]["step_all"] + a_27["splits"]["TEST"]["step_all"])

  mean_c_op = 0.5 * (ctrl_26["splits"]["TEST"]["step_op"] + ctrl_27["splits"]["TEST"]["step_op"])
  mean_c_ptr = 0.5 * (ctrl_26["splits"]["TEST"]["step_ptr"] + ctrl_27["splits"]["TEST"]["step_ptr"])
  mean_c_all = 0.5 * (ctrl_26["splits"]["TEST"]["step_all"] + ctrl_27["splits"]["TEST"]["step_all"])
  mean_c_ans = 0.5 * (ctrl_26["splits"]["TEST"]["ans"] + ctrl_27["splits"]["TEST"]["ans"])

  g5_spread = round(abs(a_26["splits"]["TEST"]["step_all"] - a_27["splits"]["TEST"]["step_all"]), 4)

  bars = {
    "G1_fit_and_valid": {
      "s2026": {"orig_all": a_26["splits"]["ORIG"]["step_all"], "test_valid": a_26["splits"]["TEST"]["valid_exec"]},
      "s2027": {"orig_all": a_27["splits"]["ORIG"]["step_all"], "test_valid": a_27["splits"]["TEST"]["valid_exec"]},
      "pass": all(
        d["splits"]["ORIG"]["step_all"] >= 0.80 and d["splits"]["TEST"]["valid_exec"] >= 0.90 for d in (a_26, a_27)
      ),
    },
    "G2_cfname_reading": {
      "s2026": {
        "cfname_ans": a_26["splits"]["CFNAME"]["ans"],
        "ratio": round(a_26["splits"]["CFNAME"]["ans"] / max(1e-6, a_26["splits"]["CFNUM"]["ans"]), 4),
      },
      "s2027": {
        "cfname_ans": a_27["splits"]["CFNAME"]["ans"],
        "ratio": round(a_27["splits"]["CFNAME"]["ans"] / max(1e-6, a_27["splits"]["CFNUM"]["ans"]), 4),
      },
      "pass": all(
        d["splits"]["CFNAME"]["ans"] >= 0.55 and (d["splits"]["CFNAME"]["ans"] / max(1e-6, d["splits"]["CFNUM"]["ans"])) >= 0.88
        for d in (a_26, a_27)
      ),
    },
    "G3_test_step_all": {
      "s2026": a_26["splits"]["TEST"]["step_all"],
      "s2027": a_27["splits"]["TEST"]["step_all"],
      "ctrl_mean": round(mean_c_all, 4),
      "wave_minus_ctrl": round(mean_a_all - mean_c_all, 4),
      "banked_stu_tick": BANKED_STU_TICK["TEST_step_all"],
      "pass": a_26["splits"]["TEST"]["step_all"] >= 0.16 and a_27["splits"]["TEST"]["step_all"] >= 0.16,
    },
    "G4_test_ans": {
      "s2026": a_26["splits"]["TEST"]["ans"],
      "s2027": a_27["splits"]["TEST"]["ans"],
      "s2026_raw_gsm8k": a_26["splits"]["TEST"]["raw_gsm8k_ans"],
      "s2027_raw_gsm8k": a_27["splits"]["TEST"]["raw_gsm8k_ans"],
      "ctrl_mean": round(mean_c_ans, 4),
      "banked_stu_tick": BANKED_STU_TICK["TEST_ans"],
      "pass": a_26["splits"]["TEST"]["ans"] >= 0.08 and a_27["splits"]["TEST"]["ans"] >= 0.08,
    },
    "G5_seed_stability": {
      "spread": g5_spread,
      "target": "<= 0.025 (miss -> run 3rd seed 2029)",
      "pass": g5_spread <= 0.025,
    },
    "G6_panel_a_cert": {
      "prec": panel_a["unanimous_prec"],
      "cov": panel_a["unanimous_cov"],
      "count": panel_a["unanimous_count"],
      "fa": panel_a["unanimous_false_accepts"],
      "banked_agree": BANKED_AGREE,
      "pass": panel_a["unanimous_prec"] >= 0.35 and panel_a["unanimous_cov"] >= 0.05,
    },
    "G7_panel_a_lift": {
      "prec": panel_a["unanimous_prec"],
      "single_mean_ans": round(mean_a_ans, 4),
      "ratio": round(panel_a["unanimous_prec"] / max(1e-6, mean_a_ans), 2),
      "panel_aurc": panel_a["aurc"],
      "single_mean_aurc": round(mean_a_aurc, 5),
      "pass": (panel_a["unanimous_prec"] >= 3.0 * mean_a_ans) and (panel_a["aurc"] < mean_a_aurc),
    },
  }

  mechanism_reads = {
    "M_Op_test_step_op": {
      "S3_A_2026": a_26["splits"]["TEST"]["step_op"],
      "S3_A_2027": a_27["splits"]["TEST"]["step_op"],
      "S3_A_mean": round(mean_a_op, 4),
      "S3_Ctrl_mean": round(mean_c_op, 4),
      "wave_minus_ctrl": round(mean_a_op - mean_c_op, 4),
      "banked_stu_tick": BANKED_STU_TICK["TEST_step_op"],
    },
    "M_Ptr_test_step_ptr": {
      "S3_A_2026": a_26["splits"]["TEST"]["step_ptr"],
      "S3_A_2027": a_27["splits"]["TEST"]["step_ptr"],
      "S3_A_mean": round(mean_a_ptr, 4),
      "S3_Ctrl_mean": round(mean_c_ptr, 4),
      "wave_minus_ctrl": round(mean_a_ptr - mean_c_ptr, 4),
      "banked_stu_tick": BANKED_STU_TICK["TEST_step_ptr"],
    },
    "step3d_data_lever_triggered": (not bars["G3_test_step_all"]["pass"]) and (mean_a_op < 0.52) and (mean_c_op < 0.52),
  }

  def _slim(d: Dict[str, object]) -> Dict[str, object]:
    return {k: v for k, v in d.items() if k != "test_preds"}

  summary = {
    "banked_reference": {"STU_TICK": BANKED_STU_TICK, "AGREE": BANKED_AGREE},
    "arms": {
      "S3_Ctrl_2026": _slim(ctrl_26),
      "S3_Ctrl_2027": _slim(ctrl_27),
      "S3_A_2026": _slim(a_26),
      "S3_A_2027": _slim(a_27),
      "S3_Arch_2028": _slim(arch_28),
      "S3_Scratch_2026": _slim(scratch_26) if scratch_26 is not None else None,
    },
    "Panel_A_3model": panel_a,
    "diag_Panel_Ctrl_2model": panel_ctrl_2,
    "mechanism_reads": mechanism_reads,
    "bars": bars,
    "all_7_pass": all(v["pass"] for v in bars.values()),
  }
  out_path = RESULTS_DIR / "wave_v3_step3.json"
  out_path.write_text(json.dumps(summary, indent=2))

  print("\n================ WAVE V3 STEP 3 (GSM8K) — FINAL SCOREBOARD ================", flush=True)
  print("Banked Reference: STU-TICK TEST step_op=0.4610 ptr=0.1925 all=0.1280 ans=0.0445 CFNAME=0.4925 | AGREE=0.2619 @ cov 0.0420")
  for label, d in (
    ("S3_Ctrl 2026", ctrl_26), ("S3_Ctrl 2027", ctrl_27),
    ("S3_A    2026", a_26), ("S3_A    2027", a_27),
    ("S3_Arch 2028", arch_28),
  ):
    t = d["splits"]["TEST"]
    o = d["splits"]["ORIG"]
    cn = d["splits"]["CFNAME"]
    print(
      f"  {label} ({d['n_params']:,}p) | ORIG_all={o['step_all']:.4f} CFNAME_ans={cn['ans']:.4f} | "
      f"TEST op={t['step_op']:.4f} ptr={t['step_ptr']:.4f} all={t['step_all']:.4f} ans={t['ans']:.4f} (raw={t['raw_gsm8k_ans']:.4f}) valid={t['valid_exec']:.4f}",
      flush=True,
    )
  if scratch_26 is not None:
    t = scratch_26["splits"]["TEST"]
    print(
      f"  S3_Scr  2026 ({scratch_26['n_params']:,}p) | ORIG_all={scratch_26['splits']['ORIG']['step_all']:.4f} | "
      f"TEST op={t['step_op']:.4f} ptr={t['step_ptr']:.4f} all={t['step_all']:.4f} ans={t['ans']:.4f} (raw={t['raw_gsm8k_ans']:.4f})",
      flush=True,
    )
  print(f"\n  SOLE PINNED PANEL A (3-model 2026+2027+2028): {panel_a}", flush=True)
  print(f"  MECHANISM READS (Wave - Ctrl): {json.dumps(mechanism_reads, indent=2)}", flush=True)
  print("\n  BARS:", flush=True)
  for k, v in bars.items():
    print(f"    [{'PASS' if v['pass'] else 'FAIL'}] {k}: {v}", flush=True)
  print(f"\n  OVERALL 7/7 PASS: {summary['all_7_pass']}", flush=True)


def run_merge_scaling() -> None:
  """Merge Step 3S S3-Ctrl Data-Scaling (25/50/100%) and Step-Budget (1.5k/3k/6k) curves and apply S1/S2 gates."""
  def _load_tag(tag: str) -> Dict[str, object]:
    return json.loads((RESULTS_DIR / f"wave_v3_step3_{tag}.json").read_text())

  def _pair_stats(t26: str, t27: str) -> Dict[str, object]:
    d26, d27 = _load_tag(t26), _load_tag(t27)
    def _m(sp: str, k: str) -> float:
      return round(0.5 * (float(d26["splits"][sp][k]) + float(d27["splits"][sp][k])), 4)
    return {
      "s2026": {"ORIG_all": d26["splits"]["ORIG"]["step_all"], "TEST": d26["splits"]["TEST"]},
      "s2027": {"ORIG_all": d27["splits"]["ORIG"]["step_all"], "TEST": d27["splits"]["TEST"]},
      "mean_ORIG_all": _m("ORIG", "step_all"),
      "mean_TEST_op": _m("TEST", "step_op"),
      "mean_TEST_ptr": _m("TEST", "step_ptr"),
      "mean_TEST_all": _m("TEST", "step_all"),
      "mean_TEST_ans": _m("TEST", "ans"),
      "mean_raw_gsm8k": _m("TEST", "raw_gsm8k_ans"),
      "mean_TEST_ece": _m("TEST", "ece"),
    }

  data_curve = {
    "25pct_n1334": _pair_stats("S3_Ctrl_f25_s3k_seed2026", "S3_Ctrl_f25_s3k_seed2027"),
    "50pct_n2668": _pair_stats("S3_Ctrl_f50_s3k_seed2026", "S3_Ctrl_f50_s3k_seed2027"),
    "100pct_n5337": _pair_stats("S3_Ctrl_seed2026", "S3_Ctrl_seed2027"),
  }
  step_curve = {
    "1500_steps": _pair_stats("S3_Ctrl_f100_s1500_seed2026", "S3_Ctrl_f100_s1500_seed2027"),
    "3000_steps": _pair_stats("S3_Ctrl_seed2026", "S3_Ctrl_seed2027"),
    "6000_steps": _pair_stats("S3_Ctrl_f100_s6000_seed2026", "S3_Ctrl_f100_s6000_seed2027"),
  }

  p25, p50, p100 = data_curve["25pct_n1334"], data_curve["50pct_n2668"], data_curve["100pct_n5337"]
  d_all_tot = round(p100["mean_TEST_all"] - p25["mean_TEST_all"], 4)
  d_ans_tot = round(p100["mean_TEST_ans"] - p25["mean_TEST_ans"], 4)
  d_all_50_100 = round(p100["mean_TEST_all"] - p50["mean_TEST_all"], 4)
  d_op_50_100 = round(p100["mean_TEST_op"] - p50["mean_TEST_op"], 4)
  d_ans_50_100 = round(p100["mean_TEST_ans"] - p50["mean_TEST_ans"], 4)
  mono_all = p25["mean_TEST_all"] < p50["mean_TEST_all"] < p100["mean_TEST_all"]

  go_step3d = mono_all and (d_all_tot >= 0.04) and (d_ans_tot >= 0.03) and (d_all_50_100 > 0) and (d_op_50_100 > 0)
  hold_step3d = (d_all_50_100 < 0.01) and (d_ans_50_100 < 0.01)
  s1_verdict = "GO_STEP_3D" if go_step3d else ("HOLD_STEP_3D" if hold_step3d else "MODERATE_SLOPE")

  s15, s30, s60 = step_curve["1500_steps"], step_curve["3000_steps"], step_curve["6000_steps"]
  d_step_3_6_all = round(s60["mean_TEST_all"] - s30["mean_TEST_all"], 4)
  d_step_3_6_ans = round(s60["mean_TEST_ans"] - s30["mean_TEST_ans"], 4)
  s2_verdict = "UNDERFIT_AT_3K" if (d_step_3_6_all >= 0.015 and d_step_3_6_ans > 0) else "NEAR_PEAK_OR_OVERFIT_AT_6K"

  out = {
    "data_scaling_curve": data_curve,
    "step_budget_curve": step_curve,
    "S1_data_gate": {
      "monotonic_all": mono_all,
      "delta_25_to_100_all": d_all_tot,
      "delta_25_to_100_ans": d_ans_tot,
      "delta_50_to_100_all": d_all_50_100,
      "delta_50_to_100_op": d_op_50_100,
      "delta_50_to_100_ans": d_ans_50_100,
      "verdict": s1_verdict,
    },
    "S2_step_gate": {
      "delta_3k_to_6k_all": d_step_3_6_all,
      "delta_3k_to_6k_ans": d_step_3_6_ans,
      "orig_1500_3000_6000": [s15["mean_ORIG_all"], s30["mean_ORIG_all"], s60["mean_ORIG_all"]],
      "verdict": s2_verdict,
    },
  }
  (RESULTS_DIR / "wave_v3_step3_scaling.json").write_text(json.dumps(out, indent=2))

  print("\n================ STEP 3S: S3-CTRL SCALING VERDICT ================", flush=True)
  print("1. DATA SCALING (fixed 3,000 steps; nested 25% ⊂ 50% ⊂ 100%):")
  for k, v in data_curve.items():
    print(f"  {k:13s} | ORIG_all={v['mean_ORIG_all']:.4f} | TEST op={v['mean_TEST_op']:.4f} ptr={v['mean_TEST_ptr']:.4f} all={v['mean_TEST_all']:.4f} ans={v['mean_TEST_ans']:.4f} (raw={v['mean_raw_gsm8k']:.4f}) ece={v['mean_TEST_ece']:.4f}")
  print(f"  -> S1 VERDICT: {out['S1_data_gate']}")
  print("\n2. STEP BUDGET (fixed 100% TRAIN n=5,337):")
  for k, v in step_curve.items():
    print(f"  {k:13s} | ORIG_all={v['mean_ORIG_all']:.4f} | TEST op={v['mean_TEST_op']:.4f} ptr={v['mean_TEST_ptr']:.4f} all={v['mean_TEST_all']:.4f} ans={v['mean_TEST_ans']:.4f} (raw={v['mean_raw_gsm8k']:.4f}) ece={v['mean_TEST_ece']:.4f}")
  print(f"  -> S2 VERDICT: {out['S2_step_gate']}")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--arm", required=True, choices=["S3_Ctrl", "S3_A", "S3_Arch", "S3_Scratch", "S3_Sil", "S3_SilP", "S3_SilT", "S3_PBT", "S3_PBT0", "S3_PBTR", "S3_PBTD", "merge", "merge_scaling"])
  ap.add_argument("--seed", type=int, default=2026)
  ap.add_argument("--steps", type=int, default=3000)
  ap.add_argument("--batch-size", type=int, default=64)
  ap.add_argument("--lr", type=float, default=1e-3)
  ap.add_argument("--train-frac", type=float, default=1.0)
  ap.add_argument("--tag", type=str, default=None)
  ap.add_argument("--scaling-eval", action="store_true", help="Evaluate ORIG + TEST only (fast scaling read)")
  ap.add_argument("--no-ckpt", action="store_true")
  args = ap.parse_args()

  if args.arm == "merge":
    run_merge()
  elif args.arm == "merge_scaling":
    run_merge_scaling()
  else:
    ev = ("ORIG", "TEST") if args.scaling_eval else ("ORIG", "CFNUM", "CFNAME", "TEST")
    run_train_eval_arm(
      args.arm,
      seed=args.seed,
      steps=args.steps,
      batch_size=args.batch_size,
      lr_max=args.lr,
      train_frac=args.train_frac,
      tag=args.tag,
      eval_splits=ev,
      save_ckpt=not args.no_ckpt,
    )


if __name__ == "__main__":
  main()

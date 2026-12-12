"""Zero-GPU Non-Oracle Re-Read for Wave V3 Step 2 (docs/V3_STEP2_PREREG.md §5 Patch).

Re-scores the saved Step 2 checkpoints (results/wave_v3_step2_romeo_seed2026.npz and 2027.npz)
WITHOUT ANY ORACLE PARAPHRASER — using ONLY the single raw test string (view 0):
  1. Single-View (S2-C): 1 model, 1 raw test string.
  2. Surface-Computable Views (3 views & 5 views): deterministic regex/token rewrites computed
     STRICTLY from the single raw input string (swapping slot-name styles & lead words without
     ever reading gold_steps or gold_y).
  3. Cross-Model Panel (V1 cert-v2 landscape invariance): Model-2026 + Model-2027 agreeing on
     the exact same single test string (view 0).
  4. Cross-Model + Surface Panel (2 models x 3 surface views = 6/6 unanimity from single view 0).

Run on CPU (zero GPU required):
  DEV=CPU PYTHONPATH=. .venv/bin/python scripts/eval_wave_v3_step2_nonoracle.py
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_state_dict

from mycelium.wave.exit_gate import compute_ece, evaluate_refusal_gate
from mycelium.wave_v3.value_space import ConceptSimplex
from mycelium.wave_v3.operators import OperatorSpec
from mycelium.wave_v3.bus import FrozenStep1Executor, oracle_execute_wiring
from mycelium.wave_v3.deduction_data import (
  DeductionDataset,
  MAX_SEQ_LEN,
  SLOT_STYLES,
  STEP0_LEAD,
  STEP1_LEAD,
  STEP2_LEAD,
  VOCAB,
  build_step2_splits,
  tokenize_text,
)
from mycelium.wave_v3.romeo_juliet import (
  RomeoBinder,
  _predict_romeo_views,
  max_coverage_at_precision,
)

RESULTS_DIR = Path("results")
INV_VOCAB = {v: k for k, v in VOCAB.items()}


def decode_tokens(tok_ids: np.ndarray) -> str:
  """Decode 1D token ID array back to raw test string (strictly surface text, zero gold access)."""
  words: List[str] = []
  for t in tok_ids.tolist():
    w = INV_VOCAB[int(t)]
    if w in ("<PAD>", "<BOS>"):
      continue
    if w == "<EOS>":
      break
    words.append(w)
  return " ".join(words)


def _rewrite_sentence_surface(sent: str, sent_idx: int, target_style: int, target_lead_idx: int | None) -> str:
  """Rewrite a single sentence's slot-naming style and optional lead phrase strictly from surface text."""
  # Split lead prefix from clause body purely by matching known surface lead phrases at start of sentence
  leads = (STEP0_LEAD, STEP1_LEAD, STEP2_LEAD)[min(sent_idx, 2)]
  lead_found = ""
  body = sent.strip()
  for ld in sorted(leads, key=len, reverse=True):
    if body.startswith(ld + " "):
      lead_found = ld
      body = body[len(ld) + 1 :]
      break

  new_lead = leads[target_lead_idx % len(leads)] if (target_lead_idx is not None and lead_found) else lead_found

  # Protect register phrases ("the first value", "the second value") before slot-name replacement
  body = body.replace("the first value", "__REG0_VAL__").replace("the second value", "__REG1_VAL__")

  # Detect which surface slot style appears in body (longest multi-word styles first)
  src_style = None
  for si in (2, 1, 0):
    if any(name in body for name in SLOT_STYLES[si]):
      src_style = si
      break

  if src_style is not None and src_style != target_style:
    # Replace via temporary placeholders so no chained collisions occur
    for k, name in enumerate(SLOT_STYLES[src_style]):
      body = body.replace(name, f"__SLOT_{k}__")
    for k, name in enumerate(SLOT_STYLES[target_style]):
      body = body.replace(f"__SLOT_{k}__", name)

  body = body.replace("__REG0_VAL__", "the first value").replace("__REG1_VAL__", "the second value")
  return f"{new_lead} {body}".strip() if new_lead else body


def surface_paraphrase_views(raw_text: str, mode: str = "3style") -> List[str]:
  """Generate strictly test-time surface-computable views from ONE raw input string (ZERO gold access).

  Modes:
    - "3style": 3 views cycling across the 3 slot-naming styles (preserving original phrasing & leads).
    - "5surface": 3 slot-naming styles + 2 deterministic lead-phrase surface rewrites (5 views total).
  """
  # Split strictly into sentences on " . " / trailing "."
  raw_sents = [s.strip() for s in raw_text.split(".") if s.strip()]
  if mode == "3style":
    configs = [(0, None), (1, None), (2, None)]
  elif mode == "5surface":
    configs = [(0, 0), (1, 1), (2, 2), (0, 2), (1, 0)]
  else:
    raise ValueError(mode)

  views: List[str] = []
  for st_i, ld_i in configs:
    rewritten = [_rewrite_sentence_surface(s, m, st_i, ld_i) + " ." for m, s in enumerate(raw_sents)]
    views.append(" ".join(rewritten))
  return views


def load_romeo_checkpoint(ckpt_path: Path) -> RomeoBinder:
  model = RomeoBinder(dropout=0.0)
  data = np.load(ckpt_path)
  sd = get_state_dict(model)
  for k, t in sd.items():
    t.assign(Tensor(data[k].astype(np.float32), device=t.device)).realize()
  return model


def _build_surface_tokens(single_view_tokens: np.ndarray, mode: str) -> np.ndarray:
  """From (N, L) view-0 tokens ONLY, build (N, V, L) surface-computed views."""
  n = single_view_tokens.shape[0]
  v = 3 if mode == "3style" else 5
  out = np.zeros((n, v, MAX_SEQ_LEN), dtype=np.int32)
  for i in range(n):
    raw = decode_tokens(single_view_tokens[i])
    views = surface_paraphrase_views(raw, mode=mode)
    for vi, txt in enumerate(views):
      out[i, vi] = tokenize_text(txt)
  return out


def score_panel_predictions(
  ops_list: List[np.ndarray],
  lhs_list: List[np.ndarray],
  rhs_list: List[np.ndarray],
  conf_list: List[np.ndarray],
  dataset: DeductionDataset,
  executor: FrozenStep1Executor,
  probe_seed: int,
) -> Dict[str, object]:
  """Grade any list of K candidate predictions [(N, 3), ...] via Juliet functional-fingerprint unanimity."""
  k_votes = len(ops_list)
  n = len(dataset)
  p = executor.p
  probe_64 = np.random.default_rng(probe_seed).integers(0, p, size=(64, 6), dtype=np.int32)
  probe_16 = np.random.default_rng(probe_seed + 1337).integers(0, p, size=(16, 6), dtype=np.int32)

  func_ok = np.zeros((n,), dtype=np.int32)
  val_ok = np.zeros((n,), dtype=np.int32)
  unanimous = np.zeros((n,), dtype=np.int32)
  panel_conf = np.zeros((n,), dtype=np.float32)

  for i in range(n):
    gold_steps = [(int(dataset.gold_ops[i, m]), int(dataset.gold_lhs[i, m]), int(dataset.gold_rhs[i, m])) for m in range(3)]
    gold_probe_64 = oracle_execute_wiring(probe_64, gold_steps, p=p)
    gold_y = int(dataset.gold_y[i])
    x_17 = np.concatenate([probe_16, dataset.slot_vals[i : i + 1]], axis=0)

    clusters: Dict[Tuple[int, ...], List[Tuple[float, int, List[Tuple[int, int, int]]]]] = {}
    for kv in range(k_votes):
      steps_k = [(int(ops_list[kv][i, m]), int(lhs_list[kv][i, m]), int(rhs_list[kv][i, m])) for m in range(3)]
      out_17 = executor.execute_wiring(x_17, steps_k)
      fp = tuple(int(z) for z in out_17[:16])
      yk = int(out_17[16])
      ck = float(conf_list[kv][i])
      clusters.setdefault(fp, []).append((ck, yk, steps_k))

    best_items = max(clusters.values(), key=lambda items: (len(items), sum(it[0] for it in items)))
    votes = len(best_items)
    best_rep = max(best_items, key=lambda it: it[0])
    win_y = best_rep[1]
    win_steps = best_rep[2]
    mean_c = float(np.mean([it[0] for it in best_items]))

    unanimous[i] = 1 if votes == k_votes else 0
    panel_conf[i] = (votes / float(k_votes)) * mean_c

    win_probe_64 = executor.execute_wiring(probe_64, win_steps)
    func_ok[i] = 1 if (np.array_equal(win_probe_64, gold_probe_64) and win_y == gold_y) else 0
    val_ok[i] = 1 if (win_y == gold_y) else 0

  acc_m = unanimous == 1
  n_acc = int(acc_m.sum())
  prec = float(func_ok[acc_m].mean()) if n_acc > 0 else 0.0
  cov = float(n_acc / float(n))
  fa = int(n_acc - int(func_ok[acc_m].sum()))
  return {
    "n": n,
    "k_panel": k_votes,
    "func_equiv": round(float(func_ok.mean()), 4),
    "val_exact": round(float(val_ok.mean()), 4),
    "unanimous_prec": round(prec, 4),
    "unanimous_cov": round(cov, 4),
    "unanimous_count": n_acc,
    "unanimous_false_accepts": fa,
    "cov_at_99": round(max_coverage_at_precision(panel_conf, func_ok, 0.99), 4),
    "aurc": round(float(evaluate_refusal_gate(panel_conf, func_ok)["aurc"]), 5),
    "ece": round(compute_ece(panel_conf, func_ok), 4),
    "_raw": {"func_ok": func_ok, "unanimous": unanimous, "conf": panel_conf},
  }


def _aggregate_ood(split_reports: Dict[str, Dict[str, object]]) -> Dict[str, object]:
  f_ok = np.concatenate([split_reports[sp]["_raw"]["func_ok"] for sp in ("ood_1", "ood_2", "ood_3")])
  unan = np.concatenate([split_reports[sp]["_raw"]["unanimous"] for sp in ("ood_1", "ood_2", "ood_3")])
  conf = np.concatenate([split_reports[sp]["_raw"]["conf"] for sp in ("ood_1", "ood_2", "ood_3")])
  n = len(f_ok)
  acc_m = unan == 1
  n_acc = int(acc_m.sum())
  prec = float(f_ok[acc_m].mean()) if n_acc > 0 else 0.0
  cov = float(n_acc / float(n))
  fa = int(n_acc - int(f_ok[acc_m].sum()))
  return {
    "n": n,
    "func_equiv": round(float(f_ok.mean()), 4),
    "unanimous_prec": round(prec, 4),
    "unanimous_cov": round(cov, 4),
    "unanimous_count": n_acc,
    "unanimous_false_accepts": fa,
    "cov_at_99": round(max_coverage_at_precision(conf, f_ok, 0.99), 4),
    "aurc": round(float(evaluate_refusal_gate(conf, f_ok)["aurc"]), 5),
    "ece": round(compute_ece(conf, f_ok), 4),
  }


def _strip_raw(rep: Dict[str, Dict[str, object]]) -> Dict[str, Dict[str, object]]:
  return {sp: {k: v for k, v in d.items() if k != "_raw"} for sp, d in rep.items()}


def main() -> None:
  mats_np = np.load(RESULTS_DIR / "wave_v3_step1_frozen_mats_2027.npy")
  simplex = ConceptSimplex(23)
  spec = OperatorSpec(23)
  executor = FrozenStep1Executor(simplex, spec, mats_np, d_bus=128, n_input_slots=6, bus_mode="qr_welch", bus_seed=101)

  m26 = load_romeo_checkpoint(RESULTS_DIR / "wave_v3_step2_romeo_seed2026.npz")
  m27 = load_romeo_checkpoint(RESULTS_DIR / "wave_v3_step2_romeo_seed2027.npz")
  models = {2026: m26, 2027: m27}

  results: Dict[str, object] = {"per_eval_split_seed": {}}

  for eval_seed in (2026, 2027):
    splits = build_step2_splits(seed=eval_seed, p=23)
    primary = models[eval_seed]
    other = models[2027 if eval_seed == 2026 else 2026]

    modes = {
      "single_view_S2C": {},
      "surface_3style_1model": {},
      "surface_5views_1model": {},
      "cross_model_2of2_view0": {},
      "cross_model_x_3style_6of6": {},
    }

    for sp_name in ("val_id", "ood_1", "ood_2", "ood_3"):
      ds = splits[sp_name]
      v0_toks = ds.tokens[:, 0]  # STRICTLY single raw test input string ONLY!

      # 1. Single-view S2-C (primary model, raw view 0)
      o1, l1, r1, c1 = _predict_romeo_views(primary, v0_toks[:, None, :], batch_size=128)
      modes["single_view_S2C"][sp_name] = score_panel_predictions(
        [o1[:, 0]], [l1[:, 0]], [r1[:, 0]], [c1[:, 0]], ds, executor, probe_seed=9001 + eval_seed
      )

      # 2. Surface-only 3-style views (primary model, computed purely from raw view 0 string)
      toks_3 = _build_surface_tokens(v0_toks, mode="3style")
      o3, l3, r3, c3 = _predict_romeo_views(primary, toks_3, batch_size=128)
      modes["surface_3style_1model"][sp_name] = score_panel_predictions(
        [o3[:, v] for v in range(3)], [l3[:, v] for v in range(3)], [r3[:, v] for v in range(3)], [c3[:, v] for v in range(3)],
        ds, executor, probe_seed=9001 + eval_seed,
      )

      # 3. Surface-only 5 views (primary model, 3 slot styles + 2 lead swaps from raw view 0 string)
      toks_5 = _build_surface_tokens(v0_toks, mode="5surface")
      o5, l5, r5, c5 = _predict_romeo_views(primary, toks_5, batch_size=128)
      modes["surface_5views_1model"][sp_name] = score_panel_predictions(
        [o5[:, v] for v in range(5)], [l5[:, v] for v in range(5)], [r5[:, v] for v in range(5)], [c5[:, v] for v in range(5)],
        ds, executor, probe_seed=9001 + eval_seed,
      )

      # 4. Cross-Model 2/2 Panel (Model-2026 + Model-2027 on EXACT SAME raw view 0!)
      o_oth, l_oth, r_oth, c_oth = _predict_romeo_views(other, v0_toks[:, None, :], batch_size=128)
      modes["cross_model_2of2_view0"][sp_name] = score_panel_predictions(
        [o1[:, 0], o_oth[:, 0]], [l1[:, 0], l_oth[:, 0]], [r1[:, 0], r_oth[:, 0]], [c1[:, 0], c_oth[:, 0]],
        ds, executor, probe_seed=9001 + eval_seed,
      )

      # 5. Cross-Model x Surface 6/6 Panel (Model-2026 + Model-2027 x 3 surface views from raw view 0!)
      o3_oth, l3_oth, r3_oth, c3_oth = _predict_romeo_views(other, toks_3, batch_size=128)
      modes["cross_model_x_3style_6of6"][sp_name] = score_panel_predictions(
        [o3[:, v] for v in range(3)] + [o3_oth[:, v] for v in range(3)],
        [l3[:, v] for v in range(3)] + [l3_oth[:, v] for v in range(3)],
        [r3[:, v] for v in range(3)] + [r3_oth[:, v] for v in range(3)],
        [c3[:, v] for v in range(3)] + [c3_oth[:, v] for v in range(3)],
        ds, executor, probe_seed=9001 + eval_seed,
      )

    seed_summary = {}
    s2c_ood_acc = _aggregate_ood(modes["single_view_S2C"])["func_equiv"]
    print(f"\n================ NON-ORACLE STEP 2 RE-READ (eval_seed={eval_seed}) ================", flush=True)
    for m_name, sp_reps in modes.items():
      ood_agg = _aggregate_ood(sp_reps)
      lift_pts = round((ood_agg["unanimous_prec"] - s2c_ood_acc) * 100.0, 2)
      d5_pass = (ood_agg["unanimous_prec"] >= 0.99) and (ood_agg["unanimous_cov"] >= 0.70)
      d7_pass = (ood_agg["unanimous_prec"] >= s2c_ood_acc + 0.03) and (ood_agg["unanimous_prec"] >= 0.99)
      ood1 = sp_reps["ood_1"]
      print(
        f"  [{m_name:26s}] OOD-1 fe={ood1['func_equiv']:.4f} unan={ood1['unanimous_prec']:.4f} (cov={ood1['unanimous_cov']:.4f}, fa={ood1['unanimous_false_accepts']:2d}) | "
        f"OOD_ALL unan={ood_agg['unanimous_prec']:.4f} (cov={ood_agg['unanimous_cov']:.4f}, fa={ood_agg['unanimous_false_accepts']:2d}) cov@99={ood_agg['cov_at_99']:.4f} | "
        f"lift={lift_pts:+5.2f} pts | D5={'PASS' if d5_pass else 'FAIL'} D7={'PASS' if d7_pass else 'FAIL'}",
        flush=True,
      )
      seed_summary[m_name] = {
        "splits": _strip_raw(sp_reps),
        "combined_ood": ood_agg,
        "D5_pass": d5_pass,
        "D7_pass": d7_pass,
        "D7_lift_pts": lift_pts,
      }
    results["per_eval_split_seed"][str(eval_seed)] = seed_summary

  out_path = RESULTS_DIR / "wave_v3_step2_nonoracle.json"
  out_path.write_text(json.dumps(results, indent=2))
  print(f"\nSaved non-oracle audit to {out_path}", flush=True)


if __name__ == "__main__":
  main()

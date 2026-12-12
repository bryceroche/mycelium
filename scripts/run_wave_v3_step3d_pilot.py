"""Wave V3 Step 3D P0 Pilot Orchestrator (Zero-GPU, docs/V3_STEP3D_PREREG.md §§1-3).

Stages:
  1. --stage prepare      : Compute W4 natural TRAIN-vs-TEST baseline + write 20 strictly TEST-fenced
                            prompt shards (.cache/step3d_p0/gen_in_00..19.jsonl, 25 R + 25 N each = 1,000 items).
  2. --stage check_w1_w2  : Run W1 (gsm_bench_data miner) + W2 (Juliet exact exec) on gen_out_*.jsonl
                            and emit strictly question-only solve_in_*.jsonl shards for W3 blind solver.
  3. --stage finalize     : Run W3 (blind solver merge) + W4 (post-hoc TEST disjointness) + export W5
                            100-item spot-audit sheet + save full P0 census & token-cost estimate.
"""
from __future__ import annotations
import argparse
import collections
import glob
import json
import re
from pathlib import Path
from typing import Dict, List
import numpy as np

from mycelium.wave_v3.gsm8k_mining import DEFAULT_GSMB_PATH
from mycelium.wave_v3.step3d_gate import (
  W4DisjointnessFilter,
  build_p0_prompt_specs,
  compute_w4_natural_baseline,
  export_w5_spot_audit,
  witness_w1_w2,
  witness_w3,
)

PILOT_DIR = Path(".cache/step3d_p0")
RESULTS_DIR = Path("results")


def _parse_numeric_answer(val) -> float | None:
  if val is None:
    return None
  if isinstance(val, (int, float)):
    return float(val) if np.isfinite(float(val)) else None
  s = str(val).strip().replace(",", "").replace("$", "")
  m = re.findall(r"-?\d+(?:\.\d+)?", s)
  if not m:
    return None
  try:
    return float(m[-1])
  except ValueError:
    return None


def stage_prepare(n_reskin: int = 500, n_novel: int = 500, shard_size: int = 50, seed: int = 2026) -> None:
  PILOT_DIR.mkdir(parents=True, exist_ok=True)

  # 1. W4 natural TRAIN-vs-TEST baseline (pinned BEFORE generation per §2)
  w4_base = compute_w4_natural_baseline()
  (PILOT_DIR / "w4_natural_baseline.json").write_text(json.dumps(w4_base, indent=2))
  print("W4 Natural TRAIN-vs-TEST Baseline:", json.dumps(w4_base), flush=True)

  # 2. Strictly TEST-fenced prompt specs (interleaved 50:50 R/N across shards)
  specs = build_p0_prompt_specs(n_reskin=n_reskin, n_novel=n_novel, seed=seed)
  r_specs = [s for s in specs if s["tier"] == "R"]
  n_specs = [s for s in specs if s["tier"] == "N"]
  half = shard_size // 2
  n_shards = max(len(r_specs), len(n_specs)) // half

  for sh in range(n_shards):
    chunk = r_specs[sh * half : (sh + 1) * half] + n_specs[sh * half : (sh + 1) * half]
    out_p = PILOT_DIR / f"gen_in_{sh:02d}.jsonl"
    out_p.write_text("\n".join(json.dumps(row) for row in chunk) + "\n")
  print(f"Wrote {n_shards} strictly TEST-fenced shards ({len(specs)} total specs) to {PILOT_DIR}/gen_in_*.jsonl", flush=True)


def stage_check_w1_w2(shards: List[int] | None = None, solve_shard_size: int = 50) -> None:
  PILOT_DIR.mkdir(parents=True, exist_ok=True)
  # Load prompt metadata to attach tier/source metadata cleanly
  spec_by_pid: Dict[str, Dict[str, object]] = {}
  for p in sorted(PILOT_DIR.glob("gen_in_*.jsonl")):
    for line in p.read_text().splitlines():
      if line.strip():
        r = json.loads(line)
        spec_by_pid[r["pid"]] = r

  gen_files = (
    [PILOT_DIR / f"gen_out_{s:02d}.jsonl" for s in shards]
    if shards is not None
    else sorted(PILOT_DIR.glob("gen_out_*.jsonl"))
  )

  census = collections.Counter()
  tier_census = {"R": collections.Counter(), "N": collections.Counter()}
  passed_w12: List[Dict[str, object]] = []
  gen_chars = 0

  for gp in gen_files:
    if not gp.exists():
      print(f"WARNING: missing {gp}", flush=True)
      continue
    for line in gp.read_text().splitlines():
      if not line.strip():
        continue
      try:
        row = json.loads(line)
      except json.JSONDecodeError:
        census["w1:bad_json"] += 1
        continue
      pid = str(row.get("pid", ""))
      sp = spec_by_pid.get(pid, {})
      tier = str(row.get("tier", sp.get("tier", "?")))
      q = str(row.get("question", ""))
      a = str(row.get("answer", ""))
      gen_chars += len(q) + len(a)

      ok, why, mined = witness_w1_w2(q, a)
      census[why] += 1
      if tier in tier_census:
        tier_census[tier][why] += 1
      if ok and mined is not None:
        mined["pid"] = pid
        mined["tier"] = tier
        mined["source_train_gid"] = sp.get("source_train_gid")
        mined["target_ops"] = sp.get("target_ops")
        passed_w12.append(mined)

  # Save W1+W2 survivors & emit STRICTLY question-only solve_in_*.jsonl shards for blind solver W3
  (PILOT_DIR / "w12_passed.jsonl").write_text("\n".join(json.dumps(r) for r in passed_w12) + ("\n" if passed_w12 else ""))
  # Clean old solve_in shards before writing fresh ones
  for old in PILOT_DIR.glob("solve_in_*.jsonl"):
    old.unlink()
  for sh, start in enumerate(range(0, len(passed_w12), solve_shard_size)):
    chunk = [{"pid": r["pid"], "question": r["question"]} for r in passed_w12[start : start + solve_shard_size]]
    (PILOT_DIR / f"solve_in_{sh:02d}.jsonl").write_text("\n".join(json.dumps(c) for c in chunk) + "\n")

  tot = sum(census.values())
  n_ok = len(passed_w12)
  rep = {
    "total_generated": tot,
    "w12_passed": n_ok,
    "w12_pass_rate": round(n_ok / float(max(1, tot)), 4),
    "approx_gen_output_tokens": int(gen_chars // 4),
    "census": dict(census),
    "by_tier": {k: dict(v) for k, v in tier_census.items()},
    "n_solve_shards": (len(passed_w12) + solve_shard_size - 1) // solve_shard_size,
  }
  (PILOT_DIR / "w12_census.json").write_text(json.dumps(rep, indent=2))
  print("W1+W2 CENSUS:", json.dumps(rep, indent=2), flush=True)


def stage_finalize(w5_n: int = 100) -> None:
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  w4_base = json.loads((PILOT_DIR / "w4_natural_baseline.json").read_text())
  w12_rep = json.loads((PILOT_DIR / "w12_census.json").read_text())
  w12_items = [json.loads(l) for l in (PILOT_DIR / "w12_passed.jsonl").read_text().splitlines() if l.strip()]

  # Load W3 blind solver answers (strictly from solve_out_*.jsonl)
  blind_by_pid: Dict[str, float | None] = {}
  solve_chars = 0
  for sp in sorted(PILOT_DIR.glob("solve_out_*.jsonl")):
    for line in sp.read_text().splitlines():
      if not line.strip():
        continue
      try:
        r = json.loads(line)
      except json.JSONDecodeError:
        continue
      solve_chars += len(line)
      pid = str(r.get("pid", ""))
      ans = _parse_numeric_answer(r.get("answer", r.get("final")))
      blind_by_pid[pid] = ans

  w4 = W4DisjointnessFilter.from_repo_cache()
  w3_counts = collections.Counter()
  w4_counts = collections.Counter()
  tier_acc = collections.Counter()
  accepted: List[Dict[str, object]] = []

  for it in w12_items:
    pid = it["pid"]
    ok3, why3 = witness_w3(it, blind_by_pid.get(pid))
    w3_counts[why3] += 1
    if not ok3:
      continue

    op_seq = tuple(op for op, _, _ in it["prog"])
    ok4, why4 = w4.check_item(it["question"], op_seq, vals=it["vals"], check_train_dup=True, record_seen=True)
    w4_counts[why4] += 1
    if not ok4:
      continue

    it["stamps"] = {"W1": True, "W2": True, "W3": True, "W4": True, "blind_ans": blind_by_pid.get(pid)}
    accepted.append(it)
    tier_acc[it.get("tier", "?")] += 1

  # Histograms vs natural TRAIN & TEST
  gsmb = json.loads(DEFAULT_GSMB_PATH.read_text())
  def _hist(items):
    st = collections.Counter(len(it["prog"]) for it in items)
    ops = collections.Counter(op for it in items for op, _, _ in it["prog"])
    mean_len = float(np.mean([len(it["toks"]) for it in items])) if items else 0.0
    return {
      "n": len(items),
      "mean_tokens": round(mean_len, 1),
      "steps_hist": {str(k): st[k] for k in sorted(st)},
      "op_share": {k: round(ops[k] / float(max(1, sum(ops.values()))), 4) for k in ("+", "-", "*", "/")},
    }

  tot_gen = int(w12_rep["total_generated"])
  n_acc = len(accepted)
  n_w3_pass = w3_counts["ok"]
  w4_test_flags = w4_counts["w4:span10"] + w4_counts["w4:jaccard"] + w4_counts["w4:sig"]
  w4_flag_rate = w4_test_flags / float(max(1, n_w3_pass))

  # Token cost estimate (input prompts + gen completions + blind solve prompts & completions)
  prompt_chars = sum(len(p.read_text()) for p in PILOT_DIR.glob("gen_in_*.jsonl"))
  solve_in_chars = sum(len(p.read_text()) for p in PILOT_DIR.glob("solve_in_*.jsonl"))
  tot_toks_est = int((prompt_chars + solve_in_chars + solve_chars) // 4) + int(w12_rep["approx_gen_output_tokens"])
  toks_per_accepted = round(tot_toks_est / float(max(1, n_acc)), 1)

  # Export W5 spot audit sheet (100 random accepted items)
  w5_md = PILOT_DIR / "w5_spot_audit_100.md"
  w5_pids = export_w5_spot_audit(accepted, w5_md, n_sample=w5_n, seed=2026)

  (PILOT_DIR / "p0_accepted.jsonl").write_text("\n".join(json.dumps(r) for r in accepted) + ("\n" if accepted else ""))

  summary = {
    "total_generated": tot_gen,
    "w12_passed": len(w12_items),
    "w3_passed": n_w3_pass,
    "w3_agreement_rate_on_w12": round(n_w3_pass / float(max(1, len(w12_items))), 4),
    "w4_accepted_final": n_acc,
    "overall_acceptance_rate": round(n_acc / float(max(1, tot_gen)), 4),
    "gate_accept_ge_40pct": (n_acc / float(max(1, tot_gen))) >= 0.40,
    "accepted_by_tier": dict(tier_acc),
    "w12_breakdown": w12_rep["census"],
    "w3_breakdown": dict(w3_counts),
    "w4_breakdown": dict(w4_counts),
    "w4_gen_test_flag_rate": round(w4_flag_rate, 5),
    "w4_natural_train_baseline": w4_base,
    "gate_w4_within_2x_natural": w4_flag_rate <= float(w4_base["max_allowed_gen_flag_rate_2x"]),
    "approx_total_tokens_est": tot_toks_est,
    "approx_tokens_per_accepted": toks_per_accepted,
    "histograms": {
      "P0_accepted": _hist(accepted),
      "GSM8K_TRAIN": _hist(gsmb["TRAIN"]),
      "GSM8K_TEST": _hist(gsmb["TEST"]),
    },
    "w5_spot_audit_path": str(w5_md),
    "w5_sample_count": len(w5_pids),
  }
  out_p = RESULTS_DIR / "wave_v3_step3d_p0_census.json"
  out_p.write_text(json.dumps(summary, indent=2))
  print("STEP 3D P0 FINAL CENSUS:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--stage", required=True, choices=["prepare", "check_w1_w2", "finalize"])
  ap.add_argument("--n-reskin", type=int, default=500)
  ap.add_argument("--n-novel", type=int, default=500)
  ap.add_argument("--shards", type=int, nargs="*", default=None)
  ap.add_argument("--w5-n", type=int, default=100)
  args = ap.parse_args()

  if args.stage == "prepare":
    stage_prepare(n_reskin=args.n_reskin, n_novel=args.n_novel)
  elif args.stage == "check_w1_w2":
    stage_check_w1_w2(shards=args.shards)
  elif args.stage == "finalize":
    stage_finalize(w5_n=args.w5_n)


if __name__ == "__main__":
  main()

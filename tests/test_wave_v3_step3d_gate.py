"""Contract & Prompting-Fence Tests for Wave V3 Step 3D (W1-W5 Gate, CPU, zero GPU)."""
from __future__ import annotations
import glob
import json

from mycelium.wave_v3.step3d_gate import (
  W4DisjointnessFilter,
  build_p0_prompt_specs,
  compute_w4_natural_baseline,
  normalize_for_w4,
  witness_w1_w2,
  witness_w3,
)


def test_w1_w2_w3_accept_and_reject():
  # Valid GSM8K record: (48 / 2) + 48 = 72
  q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether?"
  a = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nAltogether she sold 48+24 = <<48+24=72>>72 clips.\n#### 72"
  ok, why, item = witness_w1_w2(q, a)
  assert ok and why == "ok" and item is not None and item["final"] == 72.0

  # W3 blind match vs mismatch
  assert witness_w3(item, 72.0)[0] is True
  assert witness_w3(item, 70.0) == (False, "w3:blind_mismatch")
  assert witness_w3(item, None) == (False, "w3:blind_no_answer")

  # W1 rejects self-inconsistent arithmetic
  a_bad = "She sold <<48/2=25>>25 clips.\n#### 25"
  assert witness_w1_w2(q, a_bad)[0] is False

  # W2 rejects negative final
  q_neg = "Tom had 5 apples and gave away 12 apples. How many left?"
  a_neg = "Tom has 5-12=<<5-12=-7>>-7 apples.\n#### -7"
  ok_neg, why_neg, _ = witness_w1_w2(q_neg, a_neg)
  assert not ok_neg and why_neg == "w2:negative_final"


def test_w4_disjointness_and_prompting_fence():
  import pyarrow.parquet as pq
  te_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet")[0]
  te_qs = pq.read_table(te_pq).to_pydict()["question"]

  w4 = W4DisjointnessFilter.from_repo_cache()

  # Exact TEST question MUST be rejected by W4 (span10 / jaccard)
  ok_t, why_t = w4.check_item(te_qs[0], ("+", "*"))
  assert not ok_t and why_t in ("w4:span10", "w4:jaccard"), f"W4 missed exact TEST question: {why_t}"

  # Paraphrased 10-token span copy from raw TEST text MUST be rejected
  raw_span = " ".join(te_qs[1].split()[:15])
  ok_s, why_s = w4.check_item(f"A totally new prefix story then {raw_span} and different ending.", ("+",))
  assert not ok_s and why_s == "w4:span10", f"W4 missed 10-token span: {why_s}"

  # Clean novel question passes W4
  q_clean = "A bicycle repair shop stocked 18 inner tubes and sold 7 of them before noon. If a delivery crate brought 14 more tubes, how many tubes are on the shelf now?"
  ok_c, why_c = w4.check_item(q_clean, ("-", "+"))
  assert ok_c and why_c == "ok"

  # Duplicate generated question rejected on second check
  ok_d, why_d = w4.check_item(q_clean, ("-", "+"))
  assert not ok_d and why_d == "w4:dup_gen"

  # Prompting fence: build_p0_prompt_specs NEVER includes any TEST question!
  te_norm = {" ".join(normalize_for_w4(q)) for q in te_qs}
  specs = build_p0_prompt_specs(n_reskin=50, n_novel=50, seed=2026)
  assert len(specs) == 100
  for sp in specs:
    if sp["tier"] == "R":
      assert " ".join(normalize_for_w4(sp["source_question"])) not in te_norm


def test_w4_natural_baseline_runs_cleanly():
  base = compute_w4_natural_baseline()
  print("  W4 Natural TRAIN-vs-TEST baseline:", json.dumps(base), flush=True)
  assert base["n_natural_train"] == 5337
  assert 0.0 <= base["natural_flag_rate"] < 0.15

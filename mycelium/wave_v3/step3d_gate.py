"""Wave V3 Step 3D — 5-Witness Custody Gate (W1-W5), W4 Disjointness Filter, & Prompting Fence.

Implements docs/V3_STEP3D_PREREG.md §§1-3:
  - W1 (Format + existing miner): parses raw (question, answer) through scripts/gsm_bench_data.program() UNCHANGED.
  - W2 (Juliet symbolic executor): runs mined pointer program via JulietSymbolicExecutor; all steps valid,
      reproduces final within near(), and final >= 0.
  - W3 (Blind solver witness): independent model solving question-only matches final within near().
  - W4 (Post-hoc TEST disjointness — ONLY component allowed to load GSM8K-TEST!):
      * normalized text (lowercase, numerals -> <num>)
      * reject shared 10-token span with any GSM8K-TEST question (raw n=1,319)
      * reject token-set Jaccard > 0.50 with any GSM8K-TEST question
      * reject matching (op_sequence, sorted_numeral_multiset) with any representable TEST item (n=1,012)
      * deduplicate exact normalized questions against TRAIN and within generated set
  - W5 (Spot audit exporter): draws 100 random accepted items for sense/coherence audit (<= 5% fault bar).
  - Prompting fence: build_p0_prompt_specs() NEVER loads or imports GSM8K-TEST.
"""
from __future__ import annotations
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple
import numpy as np

# Reuse existing repo GSM8K miner UNCHANGED (docs/V3_STEP3D_PREREG.md §1)
_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
  sys.path.insert(0, _SCRIPTS_DIR)

import gsm_bench_data as GD  # noqa: E402
from mycelium.wave_v3.gsm8k_mining import (  # noqa: E402
  DEFAULT_GSMB_PATH,
  JulietSymbolicExecutor,
  near,
  pick_first_valid,
)

# Diverse non-LLM-ese domain seeds for Tier-N (novel) problems
NOVEL_TOPICS: Tuple[str, ...] = (
  "bakery inventory and trays",
  "carpentry lumber cuts and shelves",
  "school bus routes and field trips",
  "community garden vegetable beds",
  "bicycle repair shop parts and labor",
  "fishing boat catch and ice chests",
  "bookshop orders and shipping boxes",
  "farm stand eggs, berries, and cider",
  "high school track laps and relays",
  "hardware store paint cans and tiles",
  "restaurant prep shift and ingredients",
  "summer camp cabins and canoe trips",
  "library book returns and late fees",
  "tailor fabric yards and uniforms",
  "post office parcels and stamps",
  "coffee roaster bags and espresso shots",
  "orchard apple picking and crates",
  "local theater ticket sales and rows",
  "pet shelter dog food and kennels",
  "warehouse pallets and forklift loads",
  "hiking trail miles and water bottles",
  "print shop flyers and ink cartridges",
  "laundromat coins and wash loads",
  "music studio rehearsal hours and rentals",
  "greenhouse flower pots and soil bags",
  "swimming pool lanes and lifeguard shifts",
  "dairy farm milk jugs and cheese wheels",
  "auto garage oil changes and tire sets",
  "pizzeria dough balls and delivery runs",
  "pottery kiln batches and glaze jars",
)

# Simple regex for PERSON-like capitalized non-sentence-initial tokens when spaCy is avoided for speed
_CAP_NAME_RX = re.compile(r"\b([A-Z][a-z]{2,})\b")
_COMMON_NON_NAMES = frozenset({
  "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
  "January", "February", "March", "April", "May", "June", "July", "August",
  "September", "October", "November", "December", "The", "There", "They", "This",
  "That", "These", "Those", "When", "Where", "What", "Which", "While", "After",
  "Before", "During", "Each", "Every", "Some", "Many", "Most", "More", "Less",
  "First", "Second", "Third", "Next", "Then", "Finally", "Also", "However", "Since",
  "Because", "Although", "Unless", "Until", "If", "In", "On", "At", "To", "For",
  "From", "With", "Without", "By", "Of", "As", "An", "A", "How", "He", "She", "It",
  "We", "You", "His", "Her", "Their", "Our", "Your", "One", "Two", "Three", "Four",
  "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Half", "Quarter", "Total", "Altogether",
})


def extract_surface_names(question: str) -> Set[str]:
  """Fast deterministic capitalized-name detector (no spaCy model load needed for pilot gate)."""
  names: Set[str] = set()
  for m in _CAP_NAME_RX.finditer(question):
    w = m.group(1)
    if w not in _COMMON_NON_NAMES:
      names.add(w)
  return names


def normalize_for_w4(question: str) -> List[str]:
  """Normalize question text per §2 W4: lowercase, numerals -> '<num>', punctuation stripped."""
  toks: List[str] = []
  for m in GD.TOK.finditer(question):
    w = m.group(0)
    if GD.NUMRX.fullmatch(w):
      toks.append("<num>")
    else:
      lw = w.lower()
      if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", lw):
        toks.append(lw)
  return toks


def extract_numeral_multiset(question: str) -> Tuple[float, ...]:
  """Sorted tuple of rounded numeric literals appearing in question (for W4 op+numeral signature)."""
  vals: List[float] = []
  for m in GD.TOK.finditer(question):
    w = m.group(0)
    if GD.NUMRX.fullmatch(w):
      try:
        vals.append(round(float(w.lstrip("$").replace(",", "")), 4))
      except ValueError:
        pass
  return tuple(sorted(vals))


def _ten_grams(toks: Sequence[str]) -> Set[Tuple[str, ...]]:
  if len(toks) < 10:
    return set()
  return {tuple(toks[i : i + 10]) for i in range(len(toks) - 9)}


def witness_w1_w2(question: str, answer: str) -> Tuple[bool, str, Dict[str, object] | None]:
  """Run Witnesses W1 (format + existing gsm_bench_data miner) and W2 (Juliet exact symbolic exec, final >= 0)."""
  if not isinstance(question, str) or not isinstance(answer, str):
    return False, "w1:non_string", None
  q = question.strip()
  a = answer.strip()
  if len(q) < 15 or "####" not in a or "<<" not in a:
    return False, "w1:missing_gsm_format", None

  names = extract_surface_names(q)
  why, mined = GD.program(q, a, names)
  if why != "ok" or mined is None:
    return False, f"w1:{why}", None

  # W2: JulietSymbolicExecutor executes mined pointer program on question's numerals & licensed constants
  try:
    prog_first = [(op, pick_first_valid(va), pick_first_valid(vb)) for op, va, vb in mined["prog"]]
  except Exception:
    return False, "w2:empty_valid_set", None

  pred_val, certs = JulietSymbolicExecutor.execute_program(prog_first, mined["vals"])
  if pred_val is None or not all(c.valid for c in certs):
    return False, "w2:juliet_invalid_exec", None
  if not near(float(pred_val), float(mined["final"])):
    return False, "w2:juliet_mismatch", None
  if float(mined["final"]) < -1e-9:
    return False, "w2:negative_final", None

  mined["names"] = sorted(names)
  mined["question"] = q
  mined["answer"] = a
  return True, "ok", mined


def witness_w3(mined_item: Dict[str, object], blind_ans: float | None) -> Tuple[bool, str]:
  """Witness W3: separate blind solver (different model, question-only) agrees with final within near()."""
  if blind_ans is None:
    return False, "w3:blind_no_answer"
  if not near(float(blind_ans), float(mined_item["final"])):
    return False, "w3:blind_mismatch"
  return True, "ok"


class W4DisjointnessFilter:
  """Post-hoc TEST disjointness filter (docs/V3_STEP3D_PREREG.md §2 W4).

  THE ONLY component in Step 3D permitted to load GSM8K-TEST! Never feeds back into prompts.
  """

  def __init__(self, test_questions: Sequence[str], test_mined: Sequence[Dict[str, object]], train_questions: Sequence[str]):
    self.test_norm_sets: List[Set[str]] = []
    self.test_10grams: Set[Tuple[str, ...]] = set()
    self.test_sigs: Set[Tuple[Tuple[str, ...], Tuple[float, ...]]] = set()

    for q in test_questions:
      nt = normalize_for_w4(q)
      self.test_norm_sets.append(set(nt))
      self.test_10grams.update(_ten_grams(nt))

    for it in test_mined:
      op_seq = tuple(op for op, _, _ in it["prog"])
      # Use numeric token values present in it['vals']
      nums = tuple(sorted(round(float(v), 4) for v in it["vals"] if v is not None))
      self.test_sigs.add((op_seq, nums))

    self.train_norm_strs: Set[str] = {" ".join(normalize_for_w4(q)) for q in train_questions}
    self.seen_gen_strs: Set[str] = set()

  @classmethod
  def from_repo_cache(cls) -> "W4DisjointnessFilter":
    """Load official GSM8K train & test parquets + mined TEST items strictly for W4 filtering."""
    import pyarrow.parquet as pq
    tr_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]
    te_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet")[0]
    tr_qs = pq.read_table(tr_pq).to_pydict()["question"]
    te_qs = pq.read_table(te_pq).to_pydict()["question"]
    gsmb = json.loads(DEFAULT_GSMB_PATH.read_text())
    return cls(test_questions=te_qs, test_mined=gsmb["TEST"], train_questions=tr_qs)

  def check_item(
    self,
    question: str,
    op_seq: Tuple[str, ...],
    vals: Sequence[float | None] | None = None,
    check_train_dup: bool = True,
    record_seen: bool = True,
  ) -> Tuple[bool, str]:
    """Return (passes_w4, reason). Reasons: ok | w4:span10 | w4:jaccard | w4:sig | w4:dup_train | w4:dup_gen."""
    nt = normalize_for_w4(question)
    nstr = " ".join(nt)
    if check_train_dup and nstr in self.train_norm_strs:
      return False, "w4:dup_train"
    if record_seen and nstr in self.seen_gen_strs:
      return False, "w4:dup_gen"

    # 1. Shared 10-token span with any GSM8K-TEST question
    if _ten_grams(nt) & self.test_10grams:
      return False, "w4:span10"

    # 2. Token-set Jaccard > 0.50 with any GSM8K-TEST question
    nset = set(nt)
    if nset:
      for tset in self.test_norm_sets:
        if not tset:
          continue
        inter = len(nset & tset)
        if inter > 0:
          jacc = inter / float(len(nset | tset))
          if jacc > 0.50:
            return False, "w4:jaccard"

    # 3. Matching (op_sequence, numeral_multiset) with any representable TEST item
    if vals is not None:
      nums = tuple(sorted(round(float(v), 4) for v in vals if v is not None))
    else:
      nums = extract_numeral_multiset(question)
    if (tuple(op_seq), nums) in self.test_sigs:
      return False, "w4:sig"

    if record_seen:
      self.seen_gen_strs.add(nstr)
    return True, "ok"


def compute_w4_natural_baseline() -> Dict[str, object]:
  """Compute the §2 W4 baseline: natural GSM8K-TRAIN (n=5,337) vs. GSM8K-TEST (n=1,319 raw / 1,012 mined)."""
  import pyarrow.parquet as pq
  tr_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]
  tr_qs = pq.read_table(tr_pq).to_pydict()["question"]
  gsmb = json.loads(DEFAULT_GSMB_PATH.read_text())
  w4 = W4DisjointnessFilter.from_repo_cache()

  counts = collections.Counter()
  for it in gsmb["TRAIN"]:
    q = tr_qs[int(it["gid"])]
    op_seq = tuple(op for op, _, _ in it["prog"])
    ok, why = w4.check_item(q, op_seq, vals=it["vals"], check_train_dup=False, record_seen=False)
    counts[why] += 1

  n = len(gsmb["TRAIN"])
  flagged = n - counts["ok"]
  return {
    "n_natural_train": n,
    "ok": counts["ok"],
    "flagged_total": flagged,
    "natural_flag_rate": round(flagged / float(n), 5),
    "max_allowed_gen_flag_rate_2x": round(2.0 * flagged / float(n), 5),
    "breakdown": dict(counts),
  }


def build_p0_prompt_specs(
  n_reskin: int = 500,
  n_novel: int = 500,
  seed: int = 2026,
) -> List[Dict[str, object]]:
  """Build strictly TEST-fenced P0 prompt specs (500 Tier-R re-skins + 500 Tier-N novel).

  STRICT PROMPTING FENCE (§1.2): Loads ONLY GSM8K-TRAIN parquet + TRAIN split of gsmb_data.json.
  NEVER loads or references TEST!
  """
  import pyarrow.parquet as pq
  tr_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]
  tr_tbl = pq.read_table(tr_pq).to_pydict()
  tr_qs, tr_as = tr_tbl["question"], tr_tbl["answer"]

  # Read ONLY the TRAIN split (never read TEST!)
  gsmb_train = json.loads(DEFAULT_GSMB_PATH.read_text())["TRAIN"]
  rng = np.random.default_rng(seed)

  specs: List[Dict[str, object]] = []

  # 1. Tier-R (Re-skins): sample n_reskin distinct TRAIN items
  r_idx = rng.choice(len(gsmb_train), size=min(n_reskin, len(gsmb_train)), replace=False)
  for i, idx in enumerate(r_idx):
    it = gsmb_train[int(idx)]
    gid = int(it["gid"])
    op_seq = [op for op, _, _ in it["prog"]]
    topic = NOVEL_TOPICS[int(rng.integers(0, len(NOVEL_TOPICS)))]
    specs.append({
      "pid": f"P0_R_{i:04d}",
      "tier": "R",
      "source_train_gid": gid,
      "target_ops": op_seq,
      "topic_hint": topic,
      "source_question": tr_qs[gid],
      "source_answer": tr_as[gid],
    })

  # 2. Tier-N (Novel): sample op skeletons (length 2..8) from TRAIN's empirical op-sequence distribution
  eligible_skels = [[op for op, _, _ in it["prog"]] for it in gsmb_train if 2 <= len(it["prog"]) <= 8]
  for i in range(n_novel):
    sk = eligible_skels[int(rng.integers(0, len(eligible_skels)))]
    topic = NOVEL_TOPICS[int(rng.integers(0, len(NOVEL_TOPICS)))]
    specs.append({
      "pid": f"P0_N_{i:04d}",
      "tier": "N",
      "target_ops": sk,
      "n_steps": len(sk),
      "topic_hint": topic,
    })

  return specs


def export_w5_spot_audit(accepted_items: Sequence[Dict[str, object]], out_md: Path, n_sample: int = 100, seed: int = 2026) -> List[str]:
  """Export n_sample random accepted items to a clean Markdown review file for W5 spot audit (<= 5% fault bar)."""
  rng = np.random.default_rng(seed)
  k = min(n_sample, len(accepted_items))
  chosen_idx = rng.choice(len(accepted_items), size=k, replace=False) if k > 0 else []
  pids: List[str] = []
  lines = [
    f"# Step 3D P0 — Witness W5 Spot Audit ({k} Random Accepted Items)",
    "",
    "Check each item for: (1) coherent English story without missing constraints, (2) annotations `<<expr=res>>` match the story.",
    "Target: **fault rate ≤ 5%**.",
    "",
  ]
  for rank, idx in enumerate(chosen_idx, start=1):
    it = accepted_items[int(idx)]
    pids.append(str(it.get("pid", idx)))
    ops_str = "".join(op for op, _, _ in it["prog"])
    lines += [
      f"### {rank}. `{it.get('pid', idx)}` (tier={it.get('tier', '?')}, ops=`{ops_str}`, final=`{it['final']}`)",
      f"**Q:** {it['question']}",
      f"**A:** {it['answer']}",
      "",
    ]
  out_md.parent.mkdir(parents=True, exist_ok=True)
  out_md.write_text("\n".join(lines))
  return pids

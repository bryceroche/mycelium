"""Templated Multi-Slot Deduction Dataset for Wave V3 Step 2 (docs/V3_STEP2_PREREG.md).

Generates multi-slot algebraic computation graphs over K=6 bus slots (3-4 active + 2-3 distractors)
with 5-view paraphrased English descriptions strictly obeying the 11-04 rule (NEVER reordering sentences):
  - Depth-2 Chain:     (x_i op1 x_j) op2 x_k
  - Depth-3 Chain:     ((x_i op1 x_j) op2 x_k) op3 x_l
  - Depth-3 Fork-Join: (x_i op1 x_j) op3 (x_k op2 x_l)

Strictly disjoint splits:
  - train:  70% of ordered slot tuples, 21/27 Depth-3 op triples, 7/10 phrasing templates per op
  - val_id: seen templates, seen slot tuples, seen op triples, fresh Z_23^6 bus values
  - ood_1:  STRICTLY HELD-OUT phrasing templates (3/10 per op, all in-vocabulary words!)
  - ood_2:  STRICTLY HELD-OUT ordered slot tuples (30% withheld from training)
  - ood_3:  STRICTLY HELD-OUT Depth-3 operator triples (6/27 withheld from training)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

from mycelium.wave_v3.bus import OP_ADD, OP_SUB, OP_MUL, OP_NOP, oracle_execute_wiring

# 6 held-out Depth-3 operator triples strictly excluded from training (OOD-3)
OOD3_HELD_OUT_TRIPLES = frozenset({
  (OP_SUB, OP_MUL, OP_SUB),
  (OP_MUL, OP_SUB, OP_ADD),
  (OP_ADD, OP_SUB, OP_MUL),
  (OP_SUB, OP_ADD, OP_MUL),
  (OP_MUL, OP_ADD, OP_SUB),
  (OP_ADD, OP_MUL, OP_SUB),
})

# Slot naming styles (in-vocabulary; varied across paraphrase views)
SLOT_STYLES = (
  ("first", "second", "third", "fourth", "fifth", "sixth"),
  ("slot one", "slot two", "slot three", "slot four", "slot five", "slot six"),
  ("register one", "register two", "register three", "register four", "register five", "register six"),
)

# Register references for r0 (step 0 output) and r1 (step 1 output)
REG0_PHRASES = ("that result", "the first value", "part one")
REG1_PHRASES = ("the previous result", "the second value", "part two")

# 10 distinct phrasing templates per operator:
#   indices 0..6 = TRAIN templates (7 per op)
#   indices 7..9 = OOD-1 HELD-OUT templates (3 per op, strictly unseen compositions of in-vocab words!)
# Note: SUB includes BOTH active ("{a} minus {b}") and passive-inverted ("subtract {b} from {a}") forms!
ADD_TEMPLATES = (
  # Train (0..6)
  "add {a} and {b}",
  "take the sum of {a} and {b}",
  "compute {a} plus {b}",
  "combine {a} with {b} by adding",
  "find {a} added to {b}",
  "get the total of {a} and {b}",
  "add {b} to {a}",
  # OOD-1 held-out (7..9)
  "sum {a} with {b}",
  "compute the total of {b} plus {a}",
  "take {a} added with {b}",
)

SUB_TEMPLATES = (
  # Train (0..6) — mix of active (a - b) and passive-inverted ("subtract b from a" = a - b!)
  "subtract {b} from {a}",
  "compute {a} minus {b}",
  "take the difference of {a} minus {b}",
  "remove {b} from {a}",
  "find {a} less {b}",
  "from {a} subtract {b}",
  "take {a} minus {b}",
  # OOD-1 held-out (7..9) — mix of active and passive-inverted, 100% in-vocab words!
  "from {a} remove {b}",
  "compute the difference of {a} less {b}",
  "take {b} from {a}",
)

MUL_TEMPLATES = (
  # Train (0..6)
  "multiply {a} by {b}",
  "take the product of {a} and {b}",
  "compute {a} times {b}",
  "scale {a} by {b}",
  "find {a} multiplied by {b}",
  "multiply {b} with {a}",
  "get {a} times {b}",
  # OOD-1 held-out (7..9)
  "scale {b} with {a}",
  "compute the product of {b} times {a}",
  "take {a} multiplied with {b}",
)

OP_TEMPLATES = {OP_ADD: ADD_TEMPLATES, OP_SUB: SUB_TEMPLATES, OP_MUL: MUL_TEMPLATES}
TRAIN_TPL_IDS = list(range(7))
OOD1_TPL_IDS = list(range(7, 10))

# Sentence prefixes (strictly monotonic temporal markers — NEVER reordered per 11-04 rule)
STEP0_LEAD = ("first", "start by", "begin with")
STEP1_LEAD = ("next", "then", "second")
STEP2_LEAD = ("finally", "lastly", "third")


def build_vocab() -> Dict[str, int]:
  """Build compact deterministic word-level vocabulary covering all templates & slot names."""
  words = {"<PAD>", "<BOS>", "<EOS>", "."}
  for style in SLOT_STYLES:
    for s in style:
      words.update(s.split())
  for ph in REG0_PHRASES + REG1_PHRASES + STEP0_LEAD + STEP1_LEAD + STEP2_LEAD:
    words.update(ph.split())
  for tpls in OP_TEMPLATES.values():
    for t in tpls:
      for tok in t.replace("{a}", "").replace("{b}", "").split():
        words.add(tok)
  words.update(("to", "store", "as", "in"))
  ordered = ["<PAD>", "<BOS>", "<EOS>"] + sorted(w for w in words if w not in ("<PAD>", "<BOS>", "<EOS>"))
  return {w: i for i, w in enumerate(ordered)}


VOCAB = build_vocab()
MAX_SEQ_LEN = 48


def tokenize_text(text: str, max_len: int = MAX_SEQ_LEN) -> np.ndarray:
  """Tokenize description into fixed-length int32 token IDs (asserts zero truncation)."""
  toks = [VOCAB["<BOS>"]]
  for raw in text.replace(".", " . ").split():
    toks.append(VOCAB[raw])
  toks.append(VOCAB["<EOS>"])
  if len(toks) > max_len:
    raise ValueError(f"Description length {len(toks)} exceeds MAX_SEQ_LEN={max_len}: {text!r}")
  arr = np.zeros((max_len,), dtype=np.int32)
  arr[:len(toks)] = toks
  return arr


def _slot_tuple_bucket(slots: Tuple[int, ...]) -> int:
  """Deterministic hash bucket in 0..9 for splitting ordered slot tuples (70% train / 30% OOD-2)."""
  h = 17
  for s in slots:
    h = (h * 31 + int(s) + 3) % 1000003
  return h % 10


def render_view(
  steps: Sequence[Tuple[int, int, int]],
  is_fork_join: bool,
  tpl_pool: Sequence[int],
  rng: np.random.Generator,
  style_idx: int | None = None,
) -> str:
  """Render one English paraphrase view of a wiring, NEVER reordering sentences (11-04 rule)."""
  st_i = int(rng.integers(0, len(SLOT_STYLES))) if style_idx is None else int(style_idx) % len(SLOT_STYLES)
  s_names = SLOT_STYLES[st_i]

  def ref_name(ptr: int, step_m: int) -> str:
    if 0 <= ptr < 6:
      return s_names[ptr]
    if ptr == 6:
      return "part one" if is_fork_join else REG0_PHRASES[int(rng.integers(0, 2))]
    if ptr == 7:
      return "part two" if is_fork_join else REG1_PHRASES[int(rng.integers(0, 2))]
    raise ValueError(ptr)

  sentences: List[str] = []
  leads = (STEP0_LEAD, STEP1_LEAD, STEP2_LEAD)
  for m, (op, lhs, rhs) in enumerate(steps):
    if op == OP_NOP:
      continue
    tpl_id = int(tpl_pool[int(rng.integers(0, len(tpl_pool)))])
    clause = OP_TEMPLATES[op][tpl_id].format(a=ref_name(lhs, m), b=ref_name(rhs, m))
    lead = leads[m][int(rng.integers(0, len(leads[m])))]
    if is_fork_join and m == 0:
      sentences.append(f"{lead} {clause} as part one .")
    elif is_fork_join and m == 1:
      sentences.append(f"{lead} {clause} as part two .")
    else:
      sentences.append(f"{lead} {clause} .")
  return " ".join(sentences)


@dataclass
class DeductionDataset:
  """Batched deduction dataset with 1-view (train) or V-view (eval) tokenized descriptions."""
  tokens: np.ndarray        # (N, V, MAX_SEQ_LEN) int32
  slot_vals: np.ndarray     # (N, 6) int32 in 0..22
  gold_ops: np.ndarray      # (N, 3) int32 in {0,1,2,3}
  gold_lhs: np.ndarray      # (N, 3) int32 in 0..7
  gold_rhs: np.ndarray      # (N, 3) int32 in 0..7
  gold_y: np.ndarray        # (N,) int32 answer in 0..22
  is_depth3: np.ndarray     # (N,) int32
  is_fork: np.ndarray       # (N,) int32

  def __len__(self) -> int:
    return int(self.gold_y.shape[0])


def _sample_wiring_record(
  rng: np.random.Generator,
  split: str,
  p: int = 23,
) -> Tuple[List[Tuple[int, int, int]], bool, np.ndarray, int]:
  """Sample one (steps, is_fork_join, slot_vals, gold_y) respecting strict split boundaries."""
  while True:
    if split == "ood_3":
      depth3 = True
      is_fork = bool(rng.integers(0, 2))
    else:
      # 35% Depth-2 chain, 35% Depth-3 chain, 30% Depth-3 fork-join
      r = float(rng.random())
      depth3 = r >= 0.35
      is_fork = r >= 0.70

    if not depth3:
      # Depth-2 chain: (x_i op1 x_j) op2 x_k (3 distinct slots from 0..5 + 3 distractors)
      s = tuple(int(x) for x in rng.choice(6, size=3, replace=False))
      bucket = _slot_tuple_bucket(s)
      if split in ("train", "val_id", "ood_1") and bucket >= 7:
        continue
      if split == "ood_2" and bucket < 7:
        continue
      op1, op2 = int(rng.integers(0, 3)), int(rng.integers(0, 3))
      # Allow non-commutative prev order on step 1: 50% (r0 op2 s2), 50% (s2 op2 r0)
      if bool(rng.integers(0, 2)):
        steps = [(op1, s[0], s[1]), (op2, 6, s[2]), (OP_NOP, 0, 0)]
      else:
        steps = [(op1, s[0], s[1]), (op2, s[2], 6), (OP_NOP, 0, 0)]
    else:
      # Depth-3: 4 distinct slots from 0..5 + 2 distractors
      s = tuple(int(x) for x in rng.choice(6, size=4, replace=False))
      bucket = _slot_tuple_bucket(s)
      if split in ("train", "val_id", "ood_1", "ood_3") and bucket >= 7:
        continue
      if split == "ood_2" and bucket < 7:
        continue
      op1, op2, op3 = int(rng.integers(0, 3)), int(rng.integers(0, 3)), int(rng.integers(0, 3))
      triple = (op1, op2, op3)
      if split == "ood_3" and triple not in OOD3_HELD_OUT_TRIPLES:
        continue
      if split != "ood_3" and triple in OOD3_HELD_OUT_TRIPLES:
        continue
      if not is_fork:
        # Chain: step 0 = (s0 op1 s1), step 1 = (r0 op2 s2) or (s2 op2 r0), step 2 = (r1 op3 s3) or (s3 op3 r1)
        l1, r1 = (6, s[2]) if bool(rng.integers(0, 2)) else (s[2], 6)
        l2, r2 = (7, s[3]) if bool(rng.integers(0, 2)) else (s[3], 7)
        steps = [(op1, s[0], s[1]), (op2, l1, r1), (op3, l2, r2)]
      else:
        # Fork-Join: step 0 = (s0 op1 s1) -> r0, step 1 = (s2 op2 s3) -> r1, step 2 = (r0 op3 r1) or (r1 op3 r0)
        l2, r2 = (6, 7) if bool(rng.integers(0, 2)) else (7, 6)
        steps = [(op1, s[0], s[1]), (op2, s[2], s[3]), (op3, l2, r2)]

    slot_vals = rng.integers(0, p, size=(6,), dtype=np.int32)
    y = int(oracle_execute_wiring(slot_vals[None, :], steps, p=p)[0])
    return steps, is_fork, slot_vals, y


def build_deduction_split(
  split: str,
  n_samples: int,
  n_views: int,
  seed: int,
  p: int = 23,
) -> DeductionDataset:
  """Generate one split with n_views independent paraphrase views per problem."""
  rng = np.random.default_rng(seed)
  tpl_pool = OOD1_TPL_IDS if split == "ood_1" else TRAIN_TPL_IDS

  tokens = np.zeros((n_samples, n_views, MAX_SEQ_LEN), dtype=np.int32)
  slot_vals = np.zeros((n_samples, 6), dtype=np.int32)
  gold_ops = np.zeros((n_samples, 3), dtype=np.int32)
  gold_lhs = np.zeros((n_samples, 3), dtype=np.int32)
  gold_rhs = np.zeros((n_samples, 3), dtype=np.int32)
  gold_y = np.zeros((n_samples,), dtype=np.int32)
  is_depth3 = np.zeros((n_samples,), dtype=np.int32)
  is_fork = np.zeros((n_samples,), dtype=np.int32)

  for i in range(n_samples):
    steps, fk, sv, y = _sample_wiring_record(rng, split=split, p=p)
    slot_vals[i] = sv
    gold_y[i] = y
    is_depth3[i] = 1 if steps[2][0] != OP_NOP else 0
    is_fork[i] = 1 if fk else 0
    for m in range(3):
      gold_ops[i, m] = steps[m][0]
      gold_lhs[i, m] = steps[m][1]
      gold_rhs[i, m] = steps[m][2]
    base_style = int(rng.integers(0, len(SLOT_STYLES)))
    for v in range(n_views):
      st_idx = None if n_views == 1 else (base_style + v) % len(SLOT_STYLES)
      txt = render_view(steps, is_fork_join=fk, tpl_pool=tpl_pool, rng=rng, style_idx=st_idx)
      tokens[i, v] = tokenize_text(txt)

  return DeductionDataset(
    tokens=tokens,
    slot_vals=slot_vals,
    gold_ops=gold_ops,
    gold_lhs=gold_lhs,
    gold_rhs=gold_rhs,
    gold_y=gold_y,
    is_depth3=is_depth3,
    is_fork=is_fork,
  )


def build_step2_splits(seed: int = 2026, p: int = 23) -> Dict[str, DeductionDataset]:
  """Build all 5 splits: train (1 view, 18k) + ID / OOD-1 / OOD-2 / OOD-3 (5 views each, 800 each)."""
  return {
    "train": build_deduction_split("train", n_samples=18000, n_views=1, seed=seed, p=p),
    "val_id": build_deduction_split("val_id", n_samples=800, n_views=5, seed=seed + 11, p=p),
    "ood_1": build_deduction_split("ood_1", n_samples=800, n_views=5, seed=seed + 22, p=p),
    "ood_2": build_deduction_split("ood_2", n_samples=800, n_views=5, seed=seed + 33, p=p),
    "ood_3": build_deduction_split("ood_3", n_samples=800, n_views=5, seed=seed + 44, p=p),
  }

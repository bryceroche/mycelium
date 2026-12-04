"""Synthetic 4-task mixed-length arithmetic dataset for Mycelium Wave V2.3 Section 4.

Zero-prose, little-endian digit encoding padded to 3x3 max operand width with:
  - Task 0 (mod_add):    (a + b) mod m                  [native rotation control]
  - Task 1 (mod_affine): (a * b + c) mod m              [true wave computation kill signal]
  - Task 2 (linear_eq):  a * x + b = c, solve signed x  [multi-step + varying sign/coarse]
  - Task 3 (mul):        a * b                          [carry-bit & 2x2 -> 3x3 length gen]

Training split for Task 3 includes mixed lengths {1x1, 2x1, 1x2, 2x2, 3x1, 1x3}
padded to 3-digit width so every operand digit position (0, 1, 2) is trained while
holding out disjoint 2x2 ID and OOD 3x2 / 3x3 length-generalization splits.

Also generates offline oracle intermediate derivation labels (per-column carries,
carry-in indicators, carry-chain lengths) and varying Band-0 Matryoshka coarse labels.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple
import numpy as np

TASK_MOD_ADD = 0
TASK_MOD_AFFINE = 1
TASK_LINEAR_EQ = 2
TASK_MUL = 3
N_TASKS = 4
TASK_NAMES = ("mod_add", "mod_affine", "linear_eq", "mul")

N_OPERAND_DIGITS = 3
N_OUT_DIGITS = 6
N_COARSE_CLASSES = 6

# Feature widths (shared identically between Wave Solver and matched Baseline)
GLOBAL_DIM = N_TASKS + 3 + 4 * N_OPERAND_DIGITS * 10  # 4 + 3 + 120 = 127
PREMISE_DIM = 4 * 10 + 4  # 44 per premise slot across 4 PremiseBank slots
REL_DIM = 8 * 10  # 80 per breath k: [a[k], a[k-1], a[k-2], b[0], b[1], b[2], c[k], m[k]]

# 5 prime moduli for modular tasks (rich multi-modulus ring structure, tractable Day-1)
MODULI: Tuple[int, ...] = (11, 13, 17, 19, 23)

# Subtype codes for Task 3 multiplication
MUL_1X1 = 0
MUL_2X1 = 1
MUL_1X2 = 2
MUL_2X2 = 3
MUL_3X1 = 4
MUL_1X3 = 5
MUL_3X2 = 6
MUL_3X3 = 7
MUL_SUBTYPE_NAMES = {
  MUL_1X1: "1x1",
  MUL_2X1: "2x1",
  MUL_1X2: "1x2",
  MUL_2X2: "2x2",
  MUL_3X1: "3x1",
  MUL_1X3: "1x3",
  MUL_3X2: "3x2",
  MUL_3X3: "3x3",
}


def int_to_le_digits(val: int, width: int) -> List[int]:
  """Convert non-negative integer |val| to little-endian base-10 digits of fixed width."""
  x = abs(int(val))
  out = [0] * width
  for i in range(width):
    out[i] = x % 10
    x //= 10
  return out


def coarse_class_from_answer(y: int) -> int:
  """Varying Band-0 Matryoshka coarse label in {0..5}: sign x magnitude x parity."""
  parity = abs(y) % 2
  if y < 0:
    return 4 + parity
  mag_ge_100 = 1 if y >= 100 else 0
  return 2 * mag_ge_100 + parity


def mul_oracle_carries(a: int, b: int) -> Tuple[List[int], List[int], int]:
  """Offline oracle for little-endian base-10 multiplication carries.

  Returns:
    carry_out: list of 6 carry-outs after column k=0..5
    carry_in:  list of 6 carry-ins entering column k=0..5
    max_chain: longest consecutive run of columns with carry_out > 0
  """
  ad = int_to_le_digits(a, N_OPERAND_DIGITS)
  bd = int_to_le_digits(b, N_OPERAND_DIGITS)
  carry_out = [0] * N_OUT_DIGITS
  carry_in = [0] * N_OUT_DIGITS
  c = 0
  cur_chain = 0
  max_chain = 0
  for k in range(N_OUT_DIGITS):
    carry_in[k] = c
    total = c
    for i in range(N_OPERAND_DIGITS):
      j = k - i
      if 0 <= j < N_OPERAND_DIGITS:
        total += ad[i] * bd[j]
    c = total // 10
    carry_out[k] = c
    if c > 0:
      cur_chain += 1
      if cur_chain > max_chain:
        max_chain = cur_chain
    else:
      cur_chain = 0
  return carry_out, carry_in, max_chain


@dataclass
class ArithDataset:
  """Vectorized numpy dataset ready for fixed-shape tinygrad minibatches."""
  x_global: np.ndarray        # (N, GLOBAL_DIM) float32
  x_premises: np.ndarray      # (N, 4, PREMISE_DIM) float32
  x_rel: np.ndarray           # (N, 6, REL_DIM) float32
  y_digits: np.ndarray        # (N, 6) int32
  y_sign: np.ndarray          # (N,) int32 (0=non-neg, 1=neg)
  y_coarse: np.ndarray        # (N,) int32 in 0..5
  op_label: np.ndarray        # (N,) int32 in 0..3
  oracle_carries: np.ndarray  # (N, 6) int32
  oracle_carry_in: np.ndarray # (N, 6) int32
  max_carry_chain: np.ndarray # (N,) int32
  subtype: np.ndarray         # (N,) int32
  answers: np.ndarray         # (N,) int64 (signed exact integer answer)

  def __len__(self) -> int:
    return int(self.x_global.shape[0])

  def slice_indices(self, idx: np.ndarray) -> "ArithDataset":
    return ArithDataset(
      x_global=self.x_global[idx],
      x_premises=self.x_premises[idx],
      x_rel=self.x_rel[idx],
      y_digits=self.y_digits[idx],
      y_sign=self.y_sign[idx],
      y_coarse=self.y_coarse[idx],
      op_label=self.op_label[idx],
      oracle_carries=self.oracle_carries[idx],
      oracle_carry_in=self.oracle_carry_in[idx],
      max_carry_chain=self.max_carry_chain[idx],
      subtype=self.subtype[idx],
      answers=self.answers[idx],
    )


def _encode_records(records: Sequence[Tuple[int, int, int, int, int, int, int]]) -> ArithDataset:
  """Encode raw records (task, a, b, c, m, answer, subtype) into ArithDataset."""
  n = len(records)
  x_global = np.zeros((n, GLOBAL_DIM), dtype=np.float32)
  x_premises = np.zeros((n, 4, PREMISE_DIM), dtype=np.float32)
  x_rel = np.zeros((n, N_OUT_DIGITS, REL_DIM), dtype=np.float32)
  y_digits = np.zeros((n, N_OUT_DIGITS), dtype=np.int32)
  y_sign = np.zeros((n,), dtype=np.int32)
  y_coarse = np.zeros((n,), dtype=np.int32)
  op_label = np.zeros((n,), dtype=np.int32)
  oracle_carries = np.zeros((n, N_OUT_DIGITS), dtype=np.int32)
  oracle_carry_in = np.zeros((n, N_OUT_DIGITS), dtype=np.int32)
  max_carry_chain = np.zeros((n,), dtype=np.int32)
  subtype = np.zeros((n,), dtype=np.int32)
  answers = np.zeros((n,), dtype=np.int64)

  for idx, (task, a, b, c, m, ans, sub) in enumerate(records):
    sa = 1.0 if a < 0 else 0.0
    sb = 1.0 if b < 0 else 0.0
    sc = 1.0 if c < 0 else 0.0

    ad = int_to_le_digits(a, N_OPERAND_DIGITS)
    bd = int_to_le_digits(b, N_OPERAND_DIGITS)
    cd = int_to_le_digits(c, N_OPERAND_DIGITS)
    md = int_to_le_digits(m, N_OPERAND_DIGITS)

    # 1. Global feature vector (127 dims)
    x_global[idx, task] = 1.0
    x_global[idx, 4] = sa
    x_global[idx, 5] = sb
    x_global[idx, 6] = sc
    off = 7
    for digs in (ad, bd, cd, md):
      for d in digs:
        x_global[idx, off + d] = 1.0
        off += 10

    # 2. PremiseBank slots (4 x 44): 3 digit-position slots + 1 metadata slot
    for j in range(N_OPERAND_DIGITS):
      x_premises[idx, j, 0 + ad[j]] = 1.0
      x_premises[idx, j, 10 + bd[j]] = 1.0
      x_premises[idx, j, 20 + cd[j]] = 1.0
      x_premises[idx, j, 30 + md[j]] = 1.0
      x_premises[idx, j, 40 + j] = 1.0
    x_premises[idx, 3, task] = 1.0
    x_premises[idx, 3, 4] = sa
    x_premises[idx, 3, 5] = sb
    x_premises[idx, 3, 6] = sc
    x_premises[idx, 3, 43] = 1.0

    # 3. Relative breath-k digit view (6 x 80), strictly shift-equivariant (no k-index bit)
    for k in range(N_OUT_DIGITS):
      a_k0 = ad[k] if 0 <= k < N_OPERAND_DIGITS else 0
      a_k1 = ad[k - 1] if 0 <= (k - 1) < N_OPERAND_DIGITS else 0
      a_k2 = ad[k - 2] if 0 <= (k - 2) < N_OPERAND_DIGITS else 0
      c_k = cd[k] if 0 <= k < N_OPERAND_DIGITS else 0
      m_k = md[k] if 0 <= k < N_OPERAND_DIGITS else 0

      x_rel[idx, k, 0 + a_k0] = 1.0
      x_rel[idx, k, 10 + a_k1] = 1.0
      x_rel[idx, k, 20 + a_k2] = 1.0
      x_rel[idx, k, 30 + bd[0]] = 1.0
      x_rel[idx, k, 40 + bd[1]] = 1.0
      x_rel[idx, k, 50 + bd[2]] = 1.0
      x_rel[idx, k, 60 + c_k] = 1.0
      x_rel[idx, k, 70 + m_k] = 1.0

    # 4. Ground truth answer & Matryoshka Band-0 coarse label
    yd = int_to_le_digits(ans, N_OUT_DIGITS)
    y_digits[idx] = yd
    y_sign[idx] = 1 if ans < 0 else 0
    y_coarse[idx] = coarse_class_from_answer(ans)
    op_label[idx] = task
    subtype[idx] = sub
    answers[idx] = ans

    # 5. Offline oracle intermediate derivation / carry labels
    if task == TASK_MUL:
      co, ci, mc = mul_oracle_carries(a, b)
      oracle_carries[idx] = co
      oracle_carry_in[idx] = ci
      max_carry_chain[idx] = mc
    elif task == TASK_MOD_ADD:
      oracle_carries[idx, 0] = (a + b) // m
    elif task == TASK_MOD_AFFINE:
      oracle_carries[idx, 0] = (a * b + c) // m
    elif task == TASK_LINEAR_EQ:
      diff = abs(c - b)
      dd = int_to_le_digits(diff, 3)
      oracle_carries[idx, 0:3] = dd

  return ArithDataset(
    x_global=x_global,
    x_premises=x_premises,
    x_rel=x_rel,
    y_digits=y_digits,
    y_sign=y_sign,
    y_coarse=y_coarse,
    op_label=op_label,
    oracle_carries=oracle_carries,
    oracle_carry_in=oracle_carry_in,
    max_carry_chain=max_carry_chain,
    subtype=subtype,
    answers=answers,
  )


def _sample_unique_pairs(
  rng: np.random.Generator,
  a_lo: int,
  a_hi: int,
  b_lo: int,
  b_hi: int,
  n_train: int,
  n_val: int,
  seen: Set[Tuple[int, int, int, int, int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
  """Sample disjoint (a, b) pairs for train and val with zero overlap."""
  total_avail = (a_hi - a_lo + 1) * (b_hi - b_lo + 1)
  if total_avail <= 12000:
    # Enumerate cleanly for guaranteed exact uniqueness
    all_pairs = [(a, b) for a in range(a_lo, a_hi + 1) for b in range(b_lo, b_hi + 1)]
    perm = rng.permutation(len(all_pairs))
    picked = [all_pairs[i] for i in perm[: n_train + n_val]]
    tr = picked[:n_train]
    va = picked[n_train : n_train + n_val]
    for a, b in tr + va:
      seen.add((TASK_MUL, a, b, 0, 0))
    return tr, va

  picked_list: List[Tuple[int, int]] = []
  need = n_train + n_val
  while len(picked_list) < need:
    a = int(rng.integers(a_lo, a_hi + 1))
    b = int(rng.integers(b_lo, b_hi + 1))
    key = (TASK_MUL, a, b, 0, 0)
    if key not in seen:
      seen.add(key)
      picked_list.append((a, b))
  return picked_list[:n_train], picked_list[n_train:]


def build_day1_splits(
  seed: int = 2026,
  n_mod_add_train: int = 6000,
  n_mod_add_val: int = 1000,
  n_mod_affine_train: int = 8000,
  n_mod_affine_val: int = 1000,
  n_linear_train: int = 8000,
  n_linear_val: int = 1000,
  n_mul_2x2_train: int = 6400,
  n_mul_2x2_val: int = 1200,
  n_mul_3x1_train: int = 2400,
  n_mul_3x1_val: int = 400,
  n_mul_1x3_train: int = 2400,
  n_mul_1x3_val: int = 400,
  n_mul_3x2_train: int = 0,
  n_mul_3x2_ood: int = 1000,
  n_mul_3x3_ood: int = 1000,
) -> Dict[str, ArithDataset]:
  """Build strictly disjoint Day-1 train, ID val, and OOD length-gen splits.

  Returns dict with keys:
    - "train":       mixed 4-task training dataset (includes mul 1x1, 2x1, 1x2, 2x2, 3x1, 1x3)
    - "val_id":      disjoint held-out ID validation across all 4 tasks
    - "mul_3x2_ood": OOD 3x2 and 2x3 multiplication (never seen in train)
    - "mul_3x3_ood": OOD 3x3 multiplication (never seen in train; carry-bit length gen)
  """
  rng = np.random.default_rng(seed)
  seen: Set[Tuple[int, int, int, int, int]] = set()
  train_recs: List[Tuple[int, int, int, int, int, int, int]] = []
  val_recs: List[Tuple[int, int, int, int, int, int, int]] = []

  # --- Task 0: (a + b) mod m, a, b in [0..99], m in MODULI ---
  mod_add_items: List[Tuple[int, int, int]] = []
  while len(mod_add_items) < n_mod_add_train + n_mod_add_val:
    a = int(rng.integers(0, 100))
    b = int(rng.integers(0, 100))
    m = int(MODULI[int(rng.integers(0, len(MODULI)))])
    key = (TASK_MOD_ADD, a, b, 0, m)
    if key not in seen:
      seen.add(key)
      mod_add_items.append((a, b, m))
  for a, b, m in mod_add_items[:n_mod_add_train]:
    train_recs.append((TASK_MOD_ADD, a, b, 0, m, (a + b) % m, 0))
  for a, b, m in mod_add_items[n_mod_add_train:]:
    val_recs.append((TASK_MOD_ADD, a, b, 0, m, (a + b) % m, 0))

  # --- Task 1: (a * b + c) mod m, a, b, c in [0..m-1], m in MODULI ---
  mod_aff_all = [
    (a, b, c, m)
    for m in MODULI
    for a in range(m)
    for b in range(m)
    for c in range(m)
  ]
  perm_aff = rng.permutation(len(mod_aff_all))
  need_aff = min(len(mod_aff_all), n_mod_affine_train + n_mod_affine_val)
  for idx_i in perm_aff[:n_mod_affine_train]:
    a, b, c, m = mod_aff_all[int(idx_i)]
    seen.add((TASK_MOD_AFFINE, a, b, c, m))
    train_recs.append((TASK_MOD_AFFINE, a, b, c, m, (a * b + c) % m, 0))
  for idx_i in perm_aff[n_mod_affine_train:need_aff]:
    a, b, c, m = mod_aff_all[int(idx_i)]
    seen.add((TASK_MOD_AFFINE, a, b, c, m))
    val_recs.append((TASK_MOD_AFFINE, a, b, c, m, (a * b + c) % m, 0))

  # --- Task 2: a * x + b = c, solve for signed integer x in [-49..49] ---
  lin_items: List[Tuple[int, int, int, int]] = []
  while len(lin_items) < n_linear_train + n_linear_val:
    a = int(rng.integers(1, 10))       # 1..9
    x = int(rng.integers(-49, 50))     # signed [-49..49]
    b = int(rng.integers(-99, 100))    # signed [-99..99]
    c = a * x + b                      # in [-540..540], fits in 3 digits + sign
    key = (TASK_LINEAR_EQ, a, b, c, 0)
    if key not in seen:
      seen.add(key)
      lin_items.append((a, b, c, x))
  for a, b, c, x in lin_items[:n_linear_train]:
    train_recs.append((TASK_LINEAR_EQ, a, b, c, 0, x, 0))
  for a, b, c, x in lin_items[n_linear_train:]:
    val_recs.append((TASK_LINEAR_EQ, a, b, c, 0, x, 0))

  # --- Task 3: Mixed-length Multiplication (ID train/val: 1x1, 2x1, 1x2, 2x2, 3x1, 1x3) ---
  mul_specs = [
    (MUL_1X1, 0, 9, 0, 9, 80, 20),
    (MUL_2X1, 10, 99, 0, 9, 720, 180),
    (MUL_1X2, 0, 9, 10, 99, 720, 180),
    (MUL_2X2, 10, 99, 10, 99, n_mul_2x2_train, n_mul_2x2_val),
    (MUL_3X1, 100, 999, 0, 9, n_mul_3x1_train, n_mul_3x1_val),
    (MUL_1X3, 0, 9, 100, 999, n_mul_1x3_train, n_mul_1x3_val),
  ]
  for sub, alo, ahi, blo, bhi, ntr, nva in mul_specs:
    tr_p, va_p = _sample_unique_pairs(rng, alo, ahi, blo, bhi, ntr, nva, seen)
    for a, b in tr_p:
      train_recs.append((TASK_MUL, a, b, 0, 0, a * b, sub))
    for a, b in va_p:
      val_recs.append((TASK_MUL, a, b, 0, 0, a * b, sub))

  # Optional 3x2 / 2x3 examples added to training (strictly disjoint from mul_3x2_ood & mul_3x3_ood)
  if n_mul_3x2_train > 0:
    half_tr_3x2 = n_mul_3x2_train // 2
    tr_3x2_a, _ = _sample_unique_pairs(rng, 100, 999, 10, 99, half_tr_3x2, 0, seen)
    tr_3x2_b, _ = _sample_unique_pairs(rng, 10, 99, 100, 999, n_mul_3x2_train - half_tr_3x2, 0, seen)
    for a, b in tr_3x2_a + tr_3x2_b:
      train_recs.append((TASK_MUL, a, b, 0, 0, a * b, MUL_3X2))

  # Shuffle train and val_id deterministically
  tr_order = rng.permutation(len(train_recs))
  va_order = rng.permutation(len(val_recs))
  train_recs = [train_recs[int(i)] for i in tr_order]
  val_recs = [val_recs[int(i)] for i in va_order]

  # --- OOD Length Generalization Splits: 3x2 / 2x3 and 3x3 (ZERO overlap with train/val) ---
  half_3x2 = n_mul_3x2_ood // 2
  p_3x2_a, _ = _sample_unique_pairs(rng, 100, 999, 10, 99, half_3x2, 0, seen)
  p_3x2_b, _ = _sample_unique_pairs(rng, 10, 99, 100, 999, n_mul_3x2_ood - half_3x2, 0, seen)
  ood_3x2_recs = [(TASK_MUL, a, b, 0, 0, a * b, MUL_3X2) for a, b in p_3x2_a + p_3x2_b]

  p_3x3, _ = _sample_unique_pairs(rng, 100, 999, 100, 999, n_mul_3x3_ood, 0, seen)
  ood_3x3_recs = [(TASK_MUL, a, b, 0, 0, a * b, MUL_3X3) for a, b in p_3x3]

  return {
    "train": _encode_records(train_recs),
    "val_id": _encode_records(val_recs),
    "mul_3x2_ood": _encode_records(ood_3x2_recs),
    "mul_3x3_ood": _encode_records(ood_3x3_recs),
  }


def decode_answer_np(sign_pred: np.ndarray, digit_preds: np.ndarray) -> np.ndarray:
  """Decode (sign_pred (N,), digit_preds (N, 6)) little-endian into signed int64 answers."""
  powers = np.array([1, 10, 100, 1000, 10000, 100000], dtype=np.int64)
  mag = (digit_preds.astype(np.int64) * powers[None, :]).sum(axis=-1)
  return np.where(sign_pred == 1, -mag, mag)

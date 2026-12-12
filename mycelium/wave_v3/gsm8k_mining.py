"""GSM8K Mined-Wiring Loader, Duplicate-Value Valid-Set Contract, & Juliet Symbolic Executor (Wave V3 Step 3).

Wraps the repository's verified GSM8K calculator-annotation corpus (.cache/gsmb_data.json,
mined by scripts/gsm_bench_data.py + scripts/gsm8k_counterfactual_v2.py) for Wave V3 Step 3
(docs/V3_STEP3_PREREG.md):
  - ZERO hand-grown templates (CLAUDE.md §8: real GSM8K text only).
  - Exact duplicate-value contract: preserves complete valid pointer sets valid={'t','s','c'}
    for marginalized multi-positive training loss (-log sum_{u in valid} p(u)).
  - JulietSymbolicExecutor: exact symbolic execution over question literal values & licensed
    constant bank with hard validity certificates (executed, is_int, is_nonneg) — NEVER leaks
    numeric values back into Romeo.
  - Zero-oracle interface: execution and candidate grading strictly separate raw question inputs
    (toks, vals, isn, sid) from gold (prog, final).
"""
from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np

# Exact match to scripts/gsm_bench_data.py constants & schema
KMAX = 10
LQMAX = 240
OPS = ("+", "-", "*", "/")
OP_TO_ID = {"+": 0, "-": 1, "*": 2, "/": 3, ".": 4}  # 4 = STOP
ID_TO_OP = {v: k for k, v in OP_TO_ID.items()}
CONSTS: Tuple[float, ...] = (
  0.01, 0.1, 0.25, 0.5, 0.75,
  1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0,
  16.0, 20.0, 24.0, 30.0, 31.0, 36.0, 40.0, 50.0, 52.0, 60.0,
  100.0, 144.0, 365.0, 1000.0,
)
N_CONSTS = len(CONSTS)  # 29

DEFAULT_GSMB_PATH = Path(".cache/gsmb_data.json")
DEFAULT_TRUNK_IDX_PATH = Path(".cache/gsmb_trunk_index.json")
DEFAULT_STU_STATES_PATH = Path(".cache/gsmb_student_states.npy")


def near(a: float, b: float, tol: float = 1e-4) -> bool:
  """Numeric match helper matching scripts/gsm8k_counterfactual.py."""
  if not (math.isfinite(a) and math.isfinite(b)):
    return False
  return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


@dataclass(frozen=True)
class StepCertificate:
  """Juliet's hard symbolic execution certificate for one step (NEVER carries raw numeric values!)."""
  valid: bool
  is_int: bool
  is_nonneg: bool
  reason: str = "ok"


class JulietSymbolicExecutor:
  """Exact symbolic executor for GSM8K pointer programs with hard validity checks per step."""

  @staticmethod
  def execute_step(
    op: str,
    ptr_a: Tuple[str, int],
    ptr_b: Tuple[str, int],
    vals: Sequence[float | None],
    prior_out: Sequence[float],
  ) -> Tuple[float | None, StepCertificate]:
    """Execute one step (op, ('t'|'s'|'c', idx), ...) -> (value | None, StepCertificate)."""
    if op not in ("+", "-", "*", "/"):
      return None, StepCertificate(False, False, False, f"bad_op:{op}")

    resolved: List[float] = []
    for kind, idx in (ptr_a, ptr_b):
      if kind == "t":
        if not (0 <= idx < len(vals)) or vals[idx] is None:
          return None, StepCertificate(False, False, False, "invalid_tok_ptr")
        resolved.append(float(vals[idx]))
      elif kind == "s":
        if not (0 <= idx < len(prior_out)):
          return None, StepCertificate(False, False, False, "forward_step_ref")
        resolved.append(float(prior_out[idx]))
      elif kind == "c":
        if not (0 <= idx < N_CONSTS):
          return None, StepCertificate(False, False, False, "invalid_const_ptr")
        resolved.append(float(CONSTS[idx]))
      else:
        return None, StepCertificate(False, False, False, f"bad_kind:{kind}")

    a, b = resolved[0], resolved[1]
    if op == "+":
      r = a + b
    elif op == "-":
      r = a - b
    elif op == "*":
      r = a * b
    else:
      if abs(b) < 1e-12:
        return None, StepCertificate(False, False, False, "div_by_zero")
      r = a / b

    if not math.isfinite(r) or abs(r) > 1e12:
      return None, StepCertificate(False, False, False, "non_finite")

    is_i = abs(r - round(r)) <= 1e-6 * max(1.0, abs(r))
    return r, StepCertificate(True, is_i, r >= -1e-9, "ok")

  @classmethod
  def execute_program(
    cls,
    prog_pred: Sequence[Tuple[str, Tuple[str, int], Tuple[str, int]]],
    vals: Sequence[float | None],
  ) -> Tuple[float | None, List[StepCertificate]]:
    """Execute a full pointer program -> (final_val | None, per_step_certs).

    Any invalid step immediately terminates execution and returns final_val=None
    (scored strictly WRONG whenever gold is valid, per docs/V3_STEP3_PREREG.md §1.3).
    """
    out: List[float] = []
    certs: List[StepCertificate] = []
    if not prog_pred:
      return None, certs
    for op, pa, pb in prog_pred:
      if op == ".":
        break
      val, cert = cls.execute_step(op, pa, pb, vals, out)
      certs.append(cert)
      if not cert.valid or val is None:
        return None, certs
      out.append(val)
    return (out[-1] if out else None), certs


def unified_pointer_size(seq_len: int = LQMAX, kmax: int = KMAX, n_consts: int = N_CONSTS) -> int:
  """Unified pointer address space: [0..seq_len-1]=text tokens, [seq_len..seq_len+kmax-1]=prior steps, [..]=consts."""
  return seq_len + kmax + n_consts


def decode_unified_ptr(u_idx: int, seq_len: int = LQMAX, kmax: int = KMAX) -> Tuple[str, int]:
  """Convert unified pointer index -> ('t'|'s'|'c', local_idx)."""
  if u_idx < seq_len:
    return ("t", int(u_idx))
  if u_idx < seq_len + kmax:
    return ("s", int(u_idx - seq_len))
  return ("c", int(u_idx - seq_len - kmax))


def build_valid_pointer_mask(
  valid_dict: Dict[str, List[int]],
  seq_len: int = LQMAX,
  kmax: int = KMAX,
  n_consts: int = N_CONSTS,
) -> np.ndarray:
  """Build binary multi-positive mask (seq_len + kmax + n_consts,) for duplicate-safe marginalized NLL."""
  mask = np.zeros((seq_len + kmax + n_consts,), dtype=np.float32)
  for ti in valid_dict.get("t", ()):
    if 0 <= ti < seq_len:
      mask[ti] = 1.0
  for si in valid_dict.get("s", ()):
    if 0 <= si < kmax:
      mask[seq_len + si] = 1.0
  for ci in valid_dict.get("c", ()):
    if 0 <= ci < n_consts:
      mask[seq_len + kmax + ci] = 1.0
  return mask


def pick_first_valid(valid_dict: Dict[str, List[int]]) -> Tuple[str, int]:
  """Deterministic canonical pick matching gsm_bench_data.py sanity check (text > prior step > const)."""
  if valid_dict.get("t"):
    return ("t", int(valid_dict["t"][0]))
  if valid_dict.get("s"):
    return ("s", int(valid_dict["s"][0]))
  if valid_dict.get("c"):
    return ("c", int(valid_dict["c"][0]))
  raise ValueError(f"Empty valid pointer set: {valid_dict}")


def load_gsmb_splits(
  data_path: Path = DEFAULT_GSMB_PATH,
  trunk_idx_path: Path | None = DEFAULT_TRUNK_IDX_PATH,
) -> Dict[str, List[Dict[str, object]]]:
  """Load mined GSM8K splits ('TRAIN', 'ORIG', 'CFNUM', 'CFNAME', 'TEST') with optional trunk offsets."""
  data = json.loads(data_path.read_text())
  if trunk_idx_path is not None and trunk_idx_path.exists():
    tidx = json.loads(trunk_idx_path.read_text())
    for sp, items in data.items():
      if sp in tidx and len(tidx[sp]) == len(items):
        for it, s0 in zip(items, tidx[sp]):
          it["st0"] = int(s0)
  return data


def audit_gsm8k_corpus(data_path: Path = DEFAULT_GSMB_PATH) -> Dict[str, object]:
  """Run full integrity & duplicate-value audit on mined GSM8K splits (zero GPU)."""
  data = load_gsmb_splits(data_path, trunk_idx_path=None)
  report: Dict[str, object] = {}
  for sp in ("TRAIN", "ORIG", "CFNUM", "CFNAME", "TEST"):
    items = data[sp]
    exec_mismatches = 0
    empty_valid = 0
    total_slots = 0
    multi_valid_slots = 0
    const_slots = 0
    for it in items:
      prog_first = [(op, pick_first_valid(va), pick_first_valid(vb)) for op, va, vb in it["prog"]]
      pred_val, certs = JulietSymbolicExecutor.execute_program(prog_first, it["vals"])
      if pred_val is None or not near(pred_val, float(it["final"])):
        exec_mismatches += 1
      for _, va, vb in it["prog"]:
        for v in (va, vb):
          total_slots += 1
          m = build_valid_pointer_mask(v)
          cnt = int(m.sum())
          if cnt == 0:
            empty_valid += 1
          if cnt > 1:
            multi_valid_slots += 1
          if v.get("c"):
            const_slots += 1
    report[sp] = {
      "n": len(items),
      "gold_exec_mismatches": exec_mismatches,
      "empty_valid_sets": empty_valid,
      "total_operand_slots": total_slots,
      "multi_valid_rate": round(multi_valid_slots / float(max(1, total_slots)), 4),
      "licensed_const_rate": round(const_slots / float(max(1, total_slots)), 4),
    }
  return report

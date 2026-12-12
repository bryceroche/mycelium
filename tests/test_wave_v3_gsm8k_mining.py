"""Contract tests for Wave V3 Step 3 GSM8K Mined-Wiring & Juliet Symbolic Executor (CPU, zero GPU).

Run via:
  DEV=CPU PYTHONPATH=. .venv/bin/python -c "import tests.test_wave_v3_gsm8k_mining as t; ..."
"""
from __future__ import annotations
import numpy as np

from mycelium.wave_v3.gsm8k_mining import (
  CONSTS,
  DEFAULT_GSMB_PATH,
  KMAX,
  LQMAX,
  N_CONSTS,
  JulietSymbolicExecutor,
  audit_gsm8k_corpus,
  build_valid_pointer_mask,
  decode_unified_ptr,
  near,
)


def test_juliet_symbolic_executor_validity_and_rejection():
  # Valid 2-step program: (48 / 2) + 48 = 72
  vals = [None, 48.0, None, None]
  prog = [
    ("/", ("t", 1), ("c", CONSTS.index(2.0))),
    ("+", ("s", 0), ("t", 1)),
  ]
  ans, certs = JulietSymbolicExecutor.execute_program(prog, vals)
  assert ans is not None and near(ans, 72.0)
  assert len(certs) == 2 and all(c.valid and c.is_int and c.is_nonneg for c in certs)

  # Hard rejection on division by zero -> None
  vals_zero = [10.0, 0.0]
  ans0, certs0 = JulietSymbolicExecutor.execute_program([("/", ("t", 0), ("t", 1))], vals_zero)
  assert ans0 is None and not certs0[0].valid and certs0[0].reason == "div_by_zero"

  # Hard rejection on forward step reference (reading s0 at step 0) -> None
  ans_fwd, certs_fwd = JulietSymbolicExecutor.execute_program([("+", ("s", 0), ("t", 0))], vals_zero)
  assert ans_fwd is None and not certs_fwd[0].valid and certs_fwd[0].reason == "forward_step_ref"

  # Hard rejection on non-numeric token pointer -> None
  ans_tok, certs_tok = JulietSymbolicExecutor.execute_program([("+", ("t", 0), ("t", 1))], vals)
  assert ans_tok is None and not certs_tok[0].valid and certs_tok[0].reason == "invalid_tok_ptr"


def test_unified_pointer_roundtrip_and_multi_positive_mask():
  v = {"t": [3, 19], "s": [1], "c": [CONSTS.index(12.0)]}
  mask = build_valid_pointer_mask(v)
  assert mask.shape == (LQMAX + KMAX + N_CONSTS,)
  assert int(mask.sum()) == 4
  assert decode_unified_ptr(3) == ("t", 3)
  assert decode_unified_ptr(LQMAX + 1) == ("s", 1)
  assert decode_unified_ptr(LQMAX + KMAX + CONSTS.index(12.0)) == ("c", CONSTS.index(12.0))


def test_mined_gsm8k_corpus_zero_mismatches():
  assert DEFAULT_GSMB_PATH.exists(), "Expected cached mined GSM8K corpus at .cache/gsmb_data.json"
  rep = audit_gsm8k_corpus(DEFAULT_GSMB_PATH)
  assert rep["TRAIN"]["n"] == 5337
  assert rep["TEST"]["n"] == 1012
  assert rep["CFNUM"]["n"] == 5628
  assert rep["CFNAME"]["n"] == 1323
  for sp, stats in rep.items():
    assert stats["gold_exec_mismatches"] == 0, f"{sp} had gold execution mismatches: {stats}"
    assert stats["empty_valid_sets"] == 0, f"{sp} had empty valid sets: {stats}"

"""Mycelium Wave V3 — Shared Composable Wave-In / Wave-Out Primitives & Step 2 Deduction (pure tinygrad)."""
from mycelium.wave_v3.value_space import ConceptSimplex
from mycelium.wave_v3.operators import (
  OperatorSpec,
  HouseholderTransformTree,
  MatchedMLPTransformTree,
  compute_nursery_loss,
)
from mycelium.wave_v3.bus import (
  OP_ADD,
  OP_SUB,
  OP_MUL,
  OP_NOP,
  SharedWaveBus,
  FrozenStep1Executor,
  oracle_execute_wiring,
  run_e1_engineering_checks,
  run_induction_enumeration_ceiling,
)
from mycelium.wave_v3.deduction_data import (
  VOCAB,
  MAX_SEQ_LEN,
  DeductionDataset,
  build_deduction_split,
  build_step2_splits,
)
from mycelium.wave_v3.romeo_juliet import (
  RomeoBinder,
  FlatAnswerBaseline,
  evaluate_romeo_juliet_panel,
  evaluate_flat_baseline,
)

__all__ = [
  "ConceptSimplex",
  "OperatorSpec",
  "HouseholderTransformTree",
  "MatchedMLPTransformTree",
  "compute_nursery_loss",
  "OP_ADD",
  "OP_SUB",
  "OP_MUL",
  "OP_NOP",
  "SharedWaveBus",
  "FrozenStep1Executor",
  "oracle_execute_wiring",
  "run_e1_engineering_checks",
  "run_induction_enumeration_ceiling",
  "VOCAB",
  "MAX_SEQ_LEN",
  "DeductionDataset",
  "build_deduction_split",
  "build_step2_splits",
  "RomeoBinder",
  "FlatAnswerBaseline",
  "evaluate_romeo_juliet_panel",
  "evaluate_flat_baseline",
]
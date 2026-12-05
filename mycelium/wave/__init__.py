"""Mycelium Wave (V2.3) — Pure Differentiable Wave-Physics Primitives (tinygrad-native)."""
from mycelium.wave.complex_tensor import ComplexTensor, ComplexLinear
from mycelium.wave.unitary import (
  ButterflyMZI,
  StrangStep,
  apply_agc,
  apply_velocity_floor,
)
from mycelium.wave.optim import (
  ComplexMuon,
  ComplexCoupledAdamW,
  complex_newton_schulz,
)
from mycelium.wave.clock import TemporalClock, t6_rotate_around_anchor
from mycelium.wave.prism import SpectralEntryPrism, contrastive_operator_loss
from mycelium.wave.memory import (
  CuttingBoard,
  PremiseBank,
  PerBreathNotebook,
  repulsive_pack_step,
  min_slot_phase_gap_deg,
  confidence_brier_loss,
  confidence_bce_loss,
)
from mycelium.wave.exit_gate import (
  CalibratedExitGate,
  compute_ece,
  compute_aurc,
  random_refusal_aurc,
  evaluate_refusal_gate,
)
from mycelium.wave.carry_alu import DiscreteCarryALU
from mycelium.wave.prime_clock import PrimeClockTree
from mycelium.wave.inverse_linear import InverseLinearTree
from mycelium.wave.arith_data import (
  ArithDataset,
  build_day1_splits,
  decode_answer_np,
  TASK_NAMES,
)
from mycelium.wave.solver import WaveV23Solver, WaveBeatBlock
from mycelium.wave.baseline import LoopedTransformerBaseline, RealMuon, match_baseline_dims

__all__ = [
  "ComplexTensor",
  "ComplexLinear",
  "ButterflyMZI",
  "StrangStep",
  "apply_agc",
  "apply_velocity_floor",
  "ComplexMuon",
  "ComplexCoupledAdamW",
  "complex_newton_schulz",
  "TemporalClock",
  "t6_rotate_around_anchor",
  "SpectralEntryPrism",
  "contrastive_operator_loss",
  "CuttingBoard",
  "PremiseBank",
  "PerBreathNotebook",
  "repulsive_pack_step",
  "min_slot_phase_gap_deg",
  "confidence_brier_loss",
  "confidence_bce_loss",
  "CalibratedExitGate",
  "compute_ece",
  "compute_aurc",
  "random_refusal_aurc",
  "evaluate_refusal_gate",
  "DiscreteCarryALU",
  "PrimeClockTree",
  "InverseLinearTree",
  "ArithDataset",
  "build_day1_splits",
  "decode_answer_np",
  "TASK_NAMES",
  "WaveV23Solver",
  "WaveBeatBlock",
  "LoopedTransformerBaseline",
  "RealMuon",
  "match_baseline_dims",
]

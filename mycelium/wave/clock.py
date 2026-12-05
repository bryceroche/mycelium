"""T6 (per-breath) / T8 (per-beat) Temporal Gearbox and Tier 7 Anchor rotation.

Clock geometry (Section 2A of SPEC_DYNAMICS_V2_3.md):
- T6 (60 deg / breath): period = 24 beats (6 breaths = 360 deg).
- T8 (45 deg / beat): period = 8 beats (3 cycles across 24 beats).
- All 24 beats have unique (T6, T8) phase addresses with clean (0, 0) closure at Beat 24.
- Shared alignment gates land at Beats 0 and 12 (0 deg and 180 deg).
- Optional fast_clock=9 ablation flag supported.
"""
from __future__ import annotations
import math
from typing import List, Tuple
from tinygrad import Tensor, dtypes
from mycelium.wave.complex_tensor import ComplexTensor


class TemporalClock:
  """T6 / T8 (or optional T9) temporal phase gearbox."""

  def __init__(self, n_breaths: int = 6, beats_per_breath: int = 4, fast_clock: int = 8):
    self.n_breaths = n_breaths
    self.beats_per_breath = beats_per_breath
    self.total_beats = n_breaths * beats_per_breath
    self.fast_clock = fast_clock

  def angles_deg(self, beat_idx: int) -> Tuple[float, float]:
    """Return (t6_deg, t8_deg) in [0, 360) for a given beat index (including Beat 24 closure)."""
    breath_idx = (beat_idx // self.beats_per_breath) % self.n_breaths
    t6_deg = (360.0 / self.n_breaths) * breath_idx
    t8_deg = (360.0 / self.fast_clock) * (beat_idx % self.fast_clock)
    return (t6_deg % 360.0, t8_deg % 360.0)

  def angles_rad(self, beat_idx: int) -> Tuple[float, float]:
    d6, d8 = self.angles_deg(beat_idx)
    return (math.radians(d6), math.radians(d8))

  def schedule(self) -> List[Tuple[float, float]]:
    """Return all (t6_deg, t8_deg) addresses for beats 0..total_beats-1."""
    return [self.angles_deg(t) for t in range(self.total_beats)]

  def alignment_gates(self, tol_deg: float = 1e-6) -> List[int]:
    """Return beat indices where T6 and T8 share the exact same phase angle."""
    gates = []
    for t in range(self.total_beats):
      d6, d8 = self.angles_deg(t)
      diff = abs((d6 - d8 + 180.0) % 360.0 - 180.0)
      if diff < tol_deg:
        gates.append(t)
    return gates

  def phasors(self, beat_idx: int) -> Tuple[ComplexTensor, ComplexTensor]:
    """Return unit ComplexTensor scalars (e^{i theta_T6}, e^{i theta_T8})."""
    r6, r8 = self.angles_rad(beat_idx)
    p6 = ComplexTensor(Tensor([math.cos(r6)], dtype=dtypes.float32), Tensor([math.sin(r6)], dtype=dtypes.float32))
    p8 = ComplexTensor(Tensor([math.cos(r8)], dtype=dtypes.float32), Tensor([math.sin(r8)], dtype=dtypes.float32))
    return p6, p8


def t6_rotate_around_anchor(
  z: ComplexTensor,
  anchor_z7: ComplexTensor,
  tick_rad: float = math.pi / 3.0,
  eps: float = 1e-12,
) -> ComplexTensor:
  """Unitary 60-degree T6 rotation around stationary Tier 7 anchor.

  Decomposes z into parallel component along unit vector u = z7 / ||z7|| and
  orthogonal component z_perp = z - <u, z> u, then applies:
      z' = <u, z> u + e^{i tick_rad} z_perp
  Properties:
  - Strictly unitary (||z'||_2 == ||z||_2).
  - Leaves anchor_z7 identically stationary (||Delta z_7|| == 0).
  - 6 ticks (6 * 60 deg = 360 deg) return any z exactly to its starting state.
  """
  u_norm = anchor_z7.norm(axis=-1, keepdim=True, eps=eps)
  u = anchor_z7 / u_norm

  # Complex inner product <u, z> = sum(conj(u) * z) along last axis
  ip = (u.conj() * z).sum(axis=-1, keepdim=True)
  z_par = u * ip
  z_perp = z - z_par

  c = math.cos(tick_rad)
  s = math.sin(tick_rad)
  rot = ComplexTensor(
    Tensor(c, dtype=z.dtype),
    Tensor(s, dtype=z.dtype),
  )
  return z_par + z_perp * rot

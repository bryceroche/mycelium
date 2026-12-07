"""Day-1 Minimal Scope Mycelium Wave V2.3 Solver (pure tinygrad, zero csp_core.py).

Composes all active Day-1 primitives from docs/SPEC_DYNAMICS_V2_3.md:
  - SpectralEntryPrism (4 learned bands + Matryoshka Band-0 coarse head + op separation)
  - PremiseBank (B, 4, D) immutable problem premises (zero decay)
  - CuttingBoard (B, 16, D) + decoupled c_i (soft eviction + repulsive packing)
  - 6 breaths x 4 beats = 24 beats of:
      * T8 periodic beat phase modulation (45 deg/beat, shift-equivariant across breaths)
      * StrangStep (Butterfly MZI U_half · exp(-sigma * dt) · U_half + lead-lag + AGC + velocity floor)
      * Conjugate-lookup complex attention over [PremiseBank, CuttingBoard]
      * Nonlinear optical Kerr SPM + modSiLU complex bilinear wave interference
  - Append-only PerBreathNotebook (B, 6, D) + c_k (T6 60 deg/breath around Tier 7 anchor)
  - Shared shift-equivariant digit readout head across all 6 breaths (T6-unwrapped)
  - CalibratedExitGate (sign readout + calibrated refusal c_exit)
  - Strict optimizer split: ComplexMuon (2D complex weights) + ComplexCoupledAdamW
    (strictly zero weight decay on all MZI angles thetas/phis/psi).
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave.complex_tensor import ComplexTensor, ComplexLinear
from mycelium.wave.unitary import StrangStep, apply_agc
from mycelium.wave.optim import ComplexMuon, ComplexCoupledAdamW
from mycelium.wave.clock import TemporalClock, t6_rotate_around_anchor
from mycelium.wave.prism import SpectralEntryPrism, contrastive_operator_loss
from mycelium.wave.memory import (
  CuttingBoard,
  PremiseBank,
  PerBreathNotebook,
  confidence_brier_loss,
  confidence_bce_loss,
)
from mycelium.wave.exit_gate import CalibratedExitGate
from mycelium.wave.carry_alu import DiscreteCarryALU
from mycelium.wave.prime_clock import PrimeClockTree
from mycelium.wave.inverse_linear import InverseLinearTree
from mycelium.wave.arith_data import (
  GLOBAL_DIM,
  PREMISE_DIM,
  REL_DIM,
  N_COARSE_CLASSES,
  N_OUT_DIGITS,
  TASK_MOD_ADD,
  TASK_MOD_AFFINE,
  TASK_LINEAR_EQ,
  TASK_MUL,
)


def _complex_rms_norm(z: ComplexTensor, eps: float = 1e-6) -> ComplexTensor:
  rms = (z.abs2().mean(axis=-1, keepdim=True) + eps).sqrt()
  return z / rms


class WaveBeatBlock:
  """One beat of wave evolution: T8 modulation -> StrangStep -> Conjugate Mem Attn -> Kerr/Bilinear Mixer."""

  def __init__(
    self,
    dim: int,
    ffn_dim: int,
    n_mzi_passes: int = 2,
    dt: float = 0.5,
    sigma_init: float = 0.02,
    sigma_max: float = 0.25,
    agc_cap: float = 6.0,
    soft_agc: bool = True,
    r_min: float = 0.1,
    v_min: float = 0.02,
    use_gauss: bool = True,
  ):
    self.dim = dim
    self.ffn_dim = ffn_dim
    self.agc_cap = agc_cap
    self.soft_agc = soft_agc

    # 1. Conservative-dissipative Strang step (Butterfly MZI + Heaviside damping + lead-lag + AGC + floor)
    self.strang = StrangStep(
      dim=dim,
      n_passes=n_mzi_passes,
      dt=dt,
      sigma_init=sigma_init,
      sigma_max=sigma_max,
      phi_rj_init_deg=25.0,
      phi_rj_min_deg=12.0,
      r_min=r_min,
      v_min=v_min,
      agc_cap=agc_cap,
      soft_agc=soft_agc,
    )

    # Periodic T8 beat phase coupling strength per channel
    self.t8_mix = Tensor.full((dim,), 0.1, dtype=dtypes.float32, requires_grad=True)

    # 2. Conjugate-lookup complex attention over [PremiseBank (4), CuttingBoard (16)]
    self.mem_q = ComplexLinear(dim, dim, bias=True, use_gauss=use_gauss)
    self.mem_k = ComplexLinear(dim, dim, bias=True, use_gauss=use_gauss)
    self.mem_v = ComplexLinear(dim, dim, bias=True, use_gauss=use_gauss)
    self.mem_o = ComplexLinear(dim, dim, bias=True, use_gauss=use_gauss)

    # 3. Nonlinear wave interference: optical Kerr SPM + modSiLU complex bilinear product
    self.ffn_u = ComplexLinear(dim, ffn_dim, bias=True, use_gauss=use_gauss)
    self.ffn_v = ComplexLinear(dim, ffn_dim, bias=True, use_gauss=use_gauss)
    self.ffn_o = ComplexLinear(ffn_dim, dim, bias=True, use_gauss=use_gauss)
    self.kerr_alpha = Tensor.full((ffn_dim,), 0.15, dtype=dtypes.float32, requires_grad=True)
    self.mod_bias = Tensor.zeros(ffn_dim, dtype=dtypes.float32, requires_grad=True)

  def muon_complex_params(self) -> List[ComplexTensor]:
    return [
      self.mem_q.weight,
      self.mem_k.weight,
      self.mem_v.weight,
      self.mem_o.weight,
      self.ffn_u.weight,
      self.ffn_v.weight,
      self.ffn_o.weight,
    ]

  def complex_bias_params(self) -> List[ComplexTensor]:
    out = []
    for layer in (self.mem_q, self.mem_k, self.mem_v, self.mem_o, self.ffn_u, self.ffn_v, self.ffn_o):
      if layer.bias is not None:
        out.append(layer.bias)
    return out

  def mzi_angle_params(self) -> List[Tensor]:
    return self.strang.mzi_angle_params()

  def no_decay_real_params(self) -> List[Tensor]:
    return (
      self.strang.mzi_angle_params()
      + self.strang.physics_dial_params()
      + [self.t8_mix, self.kerr_alpha, self.mod_bias]
    )

  def __call__(
    self,
    z: ComplexTensor,
    mem: ComplexTensor,
    tier7_anchor: ComplexTensor,
    cos_t8: float,
    sin_t8: float,
    strang_mat: Optional[ComplexTensor] = None,
    mem_normed: Optional[ComplexTensor] = None,
  ) -> ComplexTensor:
    # 1. T8 periodic carrier modulation (shift-equivariant: period 8 beats = 2 breaths)
    z_rot = ComplexTensor(z.re * cos_t8 - z.im * sin_t8, z.re * sin_t8 + z.im * cos_t8)
    z = z + z_rot * self.t8_mix

    # 2. Strang step (U_half · exp(-sigma * dt) · U_half + lead-lag + AGC + velocity floor)
    if strang_mat is not None:
      z = self.strang.apply_linear_matrix(
        z,
        strang_mat,
        use_agc=True,
        use_velocity_floor=True,
        pilot_dir=tier7_anchor,
      ).contiguous()
    else:
      z = self.strang(
        z,
        use_agc=True,
        use_velocity_floor=True,
        use_lead_lag=True,
        pilot_dir=tier7_anchor,
      ).contiguous()

    # 3. Conjugate-lookup complex attention over [PremiseBank, CuttingBoard]
    zn = _complex_rms_norm(z)
    mn = _complex_rms_norm(mem) if mem_normed is None else mem_normed
    q = self.mem_q(zn)  # (B, D)
    k = self.mem_k(mn)  # (B, M, D)
    v = self.mem_v(mn)  # (B, M, D)
    # Hermitian real-part inner product Re(<q, k_m>) / sqrt(D)
    q_exp = ComplexTensor(q.re.unsqueeze(1), q.im.unsqueeze(1))
    scores = (q_exp.re * k.re + q_exp.im * k.im).sum(axis=-1) * (1.0 / math.sqrt(self.dim))
    attn = scores.softmax(axis=-1).unsqueeze(-1)  # (B, M, 1)
    ctx = ComplexTensor((attn * v.re).sum(axis=1), (attn * v.im).sum(axis=1))
    z = (z + self.mem_o(ctx)).contiguous()

    # 4. Nonlinear wave interference (Run 2 conservative core + mild soft envelope on bilinear Kerr product)
    zn2 = _complex_rms_norm(z)
    u = self.ffn_u(zn2)
    v_h = self.ffn_v(zn2)
    # Optical Kerr self-phase modulation (norm-preserving chi^(3) nonlinearity)
    phi_k = self.kerr_alpha * u.abs2().clip(0.0, 4.0)
    u_kerr = u * ComplexTensor(phi_k.cos(), phi_k.sin())
    # Phase-preserving modSiLU amplitude gate + mildly soft-bounded bilinear product
    v_gate = (v_h.abs(eps=1e-6) + self.mod_bias).sigmoid()
    inter = apply_agc(u_kerr * (v_h * v_gate), agc_cap=2.0, soft=True)
    z = apply_agc(z + self.ffn_o(inter), agc_cap=self.agc_cap, soft=self.soft_agc).contiguous()
    return z


class WaveV23Solver:
  """Day-1 Minimal Scope V2.3 Wave-Physics Solver for Section 4 Brittle Arithmetic."""

  def __init__(
    self,
    in_dim: int = GLOBAL_DIM,
    premise_dim: int = PREMISE_DIM,
    rel_dim: int = REL_DIM,
    band_dim: int = 16,
    n_bands: int = 4,
    op_dim: int = 32,
    ffn_dim: int = 128,
    n_breaths: int = 6,
    beats_per_breath: int = 4,
    n_mzi_passes: int = 1,
    n_premises: int = 4,
    n_slots: int = 16,
    coarse_classes: int = N_COARSE_CLASSES,
    agc_cap: float = 6.0,
    soft_agc: bool = True,
    cb_repel_wt: float = 0.85,
    cb_target_gap_deg: float = 35.0,
    use_carry_alu: bool = True,
    carry_gate_bias: float = -3.5,
    use_prime_clock: bool = True,
    use_inv_linear: bool = True,
    use_gauss: bool = True,
  ):
    self.dim = band_dim * n_bands
    self.band_dim = band_dim
    self.n_bands = n_bands
    self.op_dim = op_dim
    self.ffn_dim = ffn_dim
    self.n_breaths = n_breaths
    self.beats_per_breath = beats_per_breath
    self.total_beats = n_breaths * beats_per_breath
    self.n_premises = n_premises
    self.n_slots = n_slots
    self.agc_cap = agc_cap
    self.soft_agc = soft_agc
    self.cb_repel_wt = cb_repel_wt
    self.cb_target_gap_deg = cb_target_gap_deg
    self.use_carry_alu = use_carry_alu
    self.use_prime_clock = use_prime_clock
    self.use_inv_linear = use_inv_linear
    self.carry_gate_bias = float(carry_gate_bias)

    # 1. Spectral Entry Prism (4 learned bands + Matryoshka Band 0 + Concept/Op split)
    self.prism = SpectralEntryPrism(
      in_dim=in_dim,
      band_dim=band_dim,
      n_bands=n_bands,
      op_dim=op_dim,
      coarse_classes=coarse_classes,
    )

    # 2. Temporal Gearbox (T6 per-breath / T8 per-beat)
    self.clock = TemporalClock(n_breaths=n_breaths, beats_per_breath=beats_per_breath, fast_clock=8)
    # Precompute T8 (cos, sin) as Python floats for zero-overhead @TinyJit unrolling
    self._t8_cos_sin: List[Tuple[float, float]] = []
    for t in range(self.total_beats):
      _, r8 = self.clock.angles_rad(t)
      self._t8_cos_sin.append((math.cos(r8), math.sin(r8)))

    # 3. PremiseBank (B, 4, D) immutable entry projection
    self.premise_bank = PremiseBank(n_premises=n_premises, dim=self.dim)
    p_scale = 1.0 / math.sqrt(premise_dim)
    self.prem_proj_re = (Tensor.randn(premise_dim, self.dim, dtype=dtypes.float32) * p_scale).contiguous()
    self.prem_proj_im = (Tensor.randn(premise_dim, self.dim, dtype=dtypes.float32) * p_scale).contiguous()
    self.prem_proj_re.requires_grad = True
    self.prem_proj_im.requires_grad = True

    # 4. Relative breath-k operand injection + operator wave conditioning
    r_scale = 1.0 / math.sqrt(rel_dim)
    self.rel_proj_re = (Tensor.randn(rel_dim, self.dim, dtype=dtypes.float32) * r_scale).contiguous()
    self.rel_proj_im = (Tensor.randn(rel_dim, self.dim, dtype=dtypes.float32) * r_scale).contiguous()
    self.rel_proj_re.requires_grad = True
    self.rel_proj_im.requires_grad = True

    op_scale = 1.0 / math.sqrt(op_dim)
    self.op_amp_w = (Tensor.randn(op_dim, self.dim, dtype=dtypes.float32) * op_scale).contiguous()
    self.op_phi_w = (Tensor.randn(op_dim, self.dim, dtype=dtypes.float32) * op_scale).contiguous()
    self.op_amp_w.requires_grad = True
    self.op_phi_w.requires_grad = True

    # 5. CuttingBoard (B, 16, D) + complex slot seeds + write projection
    self.cutting_board = CuttingBoard(
      n_slots=n_slots,
      dim=self.dim,
      c_temp=1.0,
      repel_wt=cb_repel_wt,
      target_gap_deg=cb_target_gap_deg,
    )
    self.slot_seed = ComplexTensor.randn(1, n_slots, self.dim, scale=0.3, requires_grad=True)
    self.cb_write = ComplexLinear(self.dim, self.dim, bias=True, use_gauss=use_gauss)

    # 6. 4 beat-specific WaveBeatBlocks weight-tied across all 6 breaths (24 beats total)
    self.beats: List[WaveBeatBlock] = [
      WaveBeatBlock(
        dim=self.dim,
        ffn_dim=ffn_dim,
        n_mzi_passes=n_mzi_passes,
        dt=0.5,
        sigma_init=0.02,
        sigma_max=0.25,
        agc_cap=agc_cap,
        soft_agc=soft_agc,
        use_gauss=use_gauss,
      )
      for _ in range(beats_per_breath)
    ]

    # 7. Append-only PerBreathNotebook (B, 6, D) + c_k
    self.notebook = PerBreathNotebook(n_breaths=n_breaths, dim=self.dim)

    # 8. Shared shift-equivariant digit readout head applied to T6-unwrapped Notebook rows
    d_scale = 1.0 / math.sqrt(2 * self.dim)
    self.digit_w = (Tensor.randn(2 * self.dim, 10, dtype=dtypes.float32) * d_scale).contiguous()
    self.digit_b = Tensor.zeros(10, dtype=dtypes.float32, requires_grad=True)
    self.digit_w.requires_grad = True

    # 9. CalibratedExitGate: sign logits (2) + calibrated refusal confidence c_exit
    # Receives 2*n_breaths+2 detached digit-certainty features (per-breath max_prob, entropy, weakest-link min_max_p, mean_ent)
    self.exit_gate = CalibratedExitGate(
      dim=self.dim,
      out_dim=2,
      n_breaths=n_breaths,
      conf_dropout=0.25,
      extra_conf_dim=2 * n_breaths + 2,
    )

    # 10. Optional Bottom-Up 2-Level Base-10 Concept/Transformation Tree (Task 3)
    self.carry_alu: Optional[DiscreteCarryALU] = (
      DiscreteCarryALU(dim=self.dim, op_dim=op_dim, hidden_dim=64, gate_bias_init=carry_gate_bias)
      if use_carry_alu
      else None
    )

    # 11. Optional Prime-Geared Resonant Clock Tree (Tasks 0 & 1: mod_add, mod_affine)
    self.prime_clock: Optional[PrimeClockTree] = (
      PrimeClockTree(op_dim=op_dim, n_breaths=n_breaths) if use_prime_clock else None
    )

    # 12. Optional 28-param Inverse-Transformation Wave Tree (Task 2: signed linear_eq)
    self.inv_linear: Optional[InverseLinearTree] = (
      InverseLinearTree(op_dim=op_dim, n_breaths=n_breaths) if use_inv_linear else None
    )

  def count_parameters(self) -> int:
    seen = set()
    total = 0
    for p in get_parameters(self):
      if id(p) not in seen:
        seen.add(id(p))
        total += int(p.numel())
    return total

  def mzi_angle_params(self) -> List[Tensor]:
    out: List[Tensor] = []
    for b in self.beats:
      out.extend(b.mzi_angle_params())
    return out

  def physics_dial_params(self) -> List[Tensor]:
    out: List[Tensor] = []
    for b in self.beats:
      out.extend(b.strang.physics_dial_params())
    return out

  def build_optimizers(
    self,
    muon_lr: float = 1.5e-2,
    adam_lr: float = 2.5e-3,
    weight_decay: float = 1e-2,
    physics_lr_mult: float = 2.0,
    grad_clip: float = 1.0,
  ) -> Tuple[ComplexMuon, ComplexCoupledAdamW]:
    """Partition ALL parameters cleanly into ComplexMuon (2D complex) + ComplexCoupledAdamW (zero WD on MZI)."""
    muon_params: List[ComplexTensor] = [self.cb_write.weight]
    complex_adam_params: List[ComplexTensor] = [self.slot_seed]
    if self.cb_write.bias is not None:
      complex_adam_params.append(self.cb_write.bias)

    no_decay_real: List[Tensor] = [
      self.prism.launch_phi,
      self.prism.coarse_b,
      self.cutting_board.c_b,
      self.notebook.c_b,
      self.digit_b,
      self.exit_gate.readout_b,
      self.exit_gate.conf_b,
    ]
    if self.carry_alu is not None:
      no_decay_real.extend(self.carry_alu.no_decay_params())
    if self.prime_clock is not None:
      no_decay_real.extend(self.prime_clock.no_decay_params())
    if self.inv_linear is not None:
      no_decay_real.extend(self.inv_linear.no_decay_params())

    for b in self.beats:
      muon_params.extend(b.muon_complex_params())
      complex_adam_params.extend(b.complex_bias_params())
      no_decay_real.extend(b.no_decay_real_params())

    # Track assigned tensor ids so remaining real params go to AdamW with weight_decay
    assigned_ids = set()
    for cp in muon_params + complex_adam_params:
      assigned_ids.add(id(cp.re))
      assigned_ids.add(id(cp.im))
    for t in no_decay_real:
      assigned_ids.add(id(t))

    decay_real: List[Tensor] = []
    for p in get_parameters(self):
      if id(p) not in assigned_ids:
        assigned_ids.add(id(p))
        decay_real.append(p)

    # Sanity check: all MZI angle tensors are strictly in no_decay_real
    no_decay_ids = {id(t) for t in no_decay_real}
    for t in self.mzi_angle_params():
      assert id(t) in no_decay_ids, "MZI angle tensor missing from zero-WD group!"

    lr_mult_map = {id(t): float(physics_lr_mult) for t in self.physics_dial_params()}
    if self.prime_clock is not None:
      for t in self.prime_clock.phase_params():
        lr_mult_map[id(t)] = float(physics_lr_mult)
    if self.inv_linear is not None:
      for t in self.inv_linear.wave_params():
        lr_mult_map[id(t)] = float(max(physics_lr_mult * 2.0, 4.0))
    opt_muon = ComplexMuon(muon_params, lr=muon_lr, momentum=0.95, ns_steps=5, ns_mode="quintic", weight_decay=0.0)
    opt_adam = ComplexCoupledAdamW(
      complex_params=complex_adam_params,
      real_params=decay_real,
      no_decay_params=no_decay_real,
      lr=adam_lr,
      b1=0.9,
      b2=0.99,
      weight_decay=weight_decay,
      lr_mult_map=lr_mult_map,
      grad_clip=grad_clip,
    )
    return opt_muon, opt_adam

  def forward(
    self,
    x_global: Tensor,
    x_premises: Tensor,
    x_rel: Tensor,
    beat_probes: Optional[List[Tuple[Tensor, Tensor]]] = None,
    capture_beats: bool = False,
    force_zero_wave_route: bool = False,
    zero_core_exit_input: bool = False,
  ) -> Dict[str, object]:
    """Run 6 breaths x 4 beats = 24 beats of V2.3 wave-physics reasoning."""
    bsz = x_global.shape[0]

    # 1. Spectral Entry Prism
    z, tier7_anchor, op_embed, coarse_logits = self.prism(x_global)
    z = apply_agc(z, agc_cap=self.agc_cap, soft=self.soft_agc)

    # 2. Immutable Premise Bank (B, 4, D)
    prem_re = (x_premises.reshape(bsz * self.n_premises, -1) @ self.prem_proj_re).reshape(bsz, self.n_premises, self.dim)
    prem_im = (x_premises.reshape(bsz * self.n_premises, -1) @ self.prem_proj_im).reshape(bsz, self.n_premises, self.dim)
    premises = self.premise_bank.write_once(ComplexTensor(prem_re, prem_im))

    # 3. Cutting Board init (B, 16, D)
    slots = ComplexTensor(
      self.slot_seed.re.expand(bsz, self.n_slots, self.dim),
      self.slot_seed.im.expand(bsz, self.n_slots, self.dim),
    )

    # Operator wave modulation phasor from op_embed (Transformation conditioning, separate from Concept z)
    op_amp = 1.0 + 0.5 * (op_embed @ self.op_amp_w).tanh()
    op_phi = (op_embed @ self.op_phi_w) * math.pi
    op_mod = ComplexTensor.from_polar(op_amp, op_phi)

    nb_entries: List[ComplexTensor] = []
    slot_c_probs_list: List[Tensor] = []
    beat_states: List[ComplexTensor] = []
    alu_digit_logits_list: List[Tensor] = []
    alu_gates: List[Tensor] = []
    alu_carry_logits_list: List[Tensor] = []
    alu_carry_probs_list: List[Tensor] = []
    carry_reg = self.carry_alu.init_register(bsz) if self.carry_alu is not None else None
    prev_alu_gate: Optional[Tensor] = None

    # Compute breath-invariant pure operator-resonance routing:
    # 5-way [g_wave, g_mul, g_add, g_aff, g_lin] when all 3 resonant trees are active (4-way without inv_linear)
    routes_4way: Optional[Tensor] = None
    g_mul_override: Optional[Tensor] = None
    if self.carry_alu is not None and self.prime_clock is not None:
      wave_floor = Tensor.full((bsz, 1), -self.carry_gate_bias, device=op_embed.device, dtype=dtypes.float32)
      mul_logit = self.carry_alu.op_logit(op_embed)        # (B, 1)
      mod_logits = self.prime_clock.op_logits(op_embed)    # (B, 2)
      if self.inv_linear is not None:
        lin_logit = self.inv_linear.op_logit(op_embed)     # (B, 1)
        if force_zero_wave_route:
          tree_r = Tensor.cat(mul_logit, mod_logits, lin_logit, dim=-1).softmax(axis=-1)  # (B, 4)
          routes_4way = Tensor.cat(Tensor.zeros((bsz, 1), device=op_embed.device, dtype=dtypes.float32), tree_r, dim=-1)
        else:
          routes_4way = Tensor.cat(wave_floor, mul_logit, mod_logits, lin_logit, dim=-1).softmax(axis=-1)  # (B, 5)
      else:
        if force_zero_wave_route:
          tree_r = Tensor.cat(mul_logit, mod_logits, dim=-1).softmax(axis=-1)  # (B, 3)
          routes_4way = Tensor.cat(Tensor.zeros((bsz, 1), device=op_embed.device, dtype=dtypes.float32), tree_r, dim=-1)
        else:
          routes_4way = Tensor.cat(wave_floor, mul_logit, mod_logits, dim=-1).softmax(axis=-1)             # (B, 4)
      g_mul_override = routes_4way[:, 1:2]                 # (B, 1)

    # Pre-materialize exact (D, D) Strang operators ONCE for the 4 weight-tied beat blocks
    # (exact float32 equivalence, 12x fewer ButterflyMZI graph stages across 6 breaths)
    strang_mats = [blk.strang.as_linear_matrix(use_lead_lag=True) for blk in self.beats]

    # 4. 6 Breaths x 4 Beats = 24 Beats
    for k in range(self.n_breaths):
      # Relative breath-k operand slice injection (shift-equivariant) + gated discrete carry-in
      xk = x_rel[:, k, :]
      u_rel = ComplexTensor(xk @ self.rel_proj_re, xk @ self.rel_proj_im)
      z = z + u_rel * op_mod
      if self.carry_alu is not None and carry_reg is not None and prev_alu_gate is not None:
        c_inj = self.carry_alu.embed_carry(carry_reg)
        z = ComplexTensor(z.re + prev_alu_gate * c_inj.re, z.im + prev_alu_gate * c_inj.im)

      mem = ComplexTensor.cat([premises, slots], dim=1)  # (B, 20, D)
      mem_normed = _complex_rms_norm(mem).contiguous()

      for b in range(self.beats_per_breath):
        beat_idx = k * self.beats_per_breath + b
        cos_t8, sin_t8 = self._t8_cos_sin[beat_idx]
        z = self.beats[b](
          z, mem, tier7_anchor, cos_t8, sin_t8,
          strang_mat=strang_mats[b],
          mem_normed=mem_normed,
        )

        if beat_probes is not None:
          pr_re, pr_im = beat_probes[beat_idx]
          z = ComplexTensor(z.re + pr_re, z.im + pr_im)
        if capture_beats:
          beat_states.append(z)

      # Bottom-Up 2-Level Concept/Transformation Tree step at Beat 4 (zero MLPs!)
      if self.carry_alu is not None and carry_reg is not None:
        c_dig_logits_k, carry_reg, g_alu_k, c_logits_k = self.carry_alu.step(
          z, xk, op_embed, carry_reg, g_alu_override=g_mul_override
        )
        prev_alu_gate = g_alu_k
        alu_digit_logits_list.append(c_dig_logits_k)
        alu_gates.append(g_alu_k)
        alu_carry_logits_list.append(c_logits_k)
        alu_carry_probs_list.append(carry_reg)

      # End-of-breath Cutting Board write + confidence + soft eviction + repulsive packing
      z_exp = ComplexTensor(z.re.unsqueeze(1), z.im.unsqueeze(1))
      w_scores = (slots.re * z_exp.re + slots.im * z_exp.im).sum(axis=-1) * (1.0 / math.sqrt(self.dim))
      w_write = w_scores.softmax(axis=-1).unsqueeze(-1)  # (B, 16, 1)
      cand = self.cb_write(z)
      cand_exp = ComplexTensor(cand.re.unsqueeze(1), cand.im.unsqueeze(1))
      slots = ComplexTensor(
        slots.re * (1.0 - 0.5 * w_write) + cand_exp.re * (0.5 * w_write),
        slots.im * (1.0 - 0.5 * w_write) + cand_exp.im * (0.5 * w_write),
      )
      slot_c_probs, slot_c_logits = self.cutting_board.score_confidence(slots)
      slots, slot_c_probs = self.cutting_board.soft_evict(slots, slot_c_logits, min_gate=0.15)
      slots = apply_agc(self.cutting_board.pack(slots), agc_cap=self.agc_cap, soft=self.soft_agc).contiguous()
      slot_c_probs_list.append(slot_c_probs)

      # Append-only Notebook entry with unitary T6 60 deg/breath rotation around Tier 7 anchor
      t6_angle = k * (math.pi / 3.0)
      z_t6 = t6_rotate_around_anchor(z, tier7_anchor, tick_rad=t6_angle).contiguous() if k > 0 else z
      nb_entries.append(z_t6)

    # 5. Stack Per-Breath Notebook (B, 6, D) + per-breath confidence c_k (B, 6)
    notebook, nb_c, nb_c_logits = self.notebook.stack_entries(nb_entries)

    # 6. Shared shift-equivariant digit readout (unwrap T6 cleanly via exact unitary inverse)
    canon_rows: List[ComplexTensor] = []
    for k in range(self.n_breaths):
      row_k = notebook[:, k, :]
      if k > 0:
        row_k = t6_rotate_around_anchor(row_k, tier7_anchor, tick_rad=-k * (math.pi / 3.0))
      canon_rows.append(row_k)
    nb_canon = ComplexTensor.stack(canon_rows, dim=1)  # (B, 6, D)
    nb_feat = Tensor.cat(nb_canon.re, nb_canon.im, dim=-1)  # (B, 6, 2D)
    # Light train-time readout dropout on flat Wave core only (curbs non-mul overfitting & keeps c_exit honest)
    nb_feat_read = nb_feat.dropout(0.20)
    wave_digit_logits = (nb_feat_read.reshape(bsz * self.n_breaths, 2 * self.dim) @ self.digit_w + self.digit_b).reshape(
      bsz, self.n_breaths, 10
    )
    lin_sign_logits_opt: Optional[Tensor] = None
    lin_digit_logits_opt: Optional[Tensor] = None
    mod_add_logits_opt: Optional[Tensor] = None
    mod_aff_logits_opt: Optional[Tensor] = None
    carry_digit_logits_opt: Optional[Tensor] = None
    g_lin_opt: Optional[Tensor] = None
    if self.carry_alu is not None and self.prime_clock is not None and routes_4way is not None:
      carry_digit_logits = Tensor.stack(*alu_digit_logits_list, dim=1)     # (B, 6, 10)
      carry_digit_logits_opt = carry_digit_logits
      mod_add_logits, mod_aff_logits = self.prime_clock.forward(x_global)  # each (B, 6, 10)
      mod_add_logits_opt = mod_add_logits
      mod_aff_logits_opt = mod_aff_logits
      g_wave = routes_4way[:, 0:1].unsqueeze(-1)  # (B, 1, 1)
      g_mul = routes_4way[:, 1:2].unsqueeze(-1)   # (B, 1, 1)
      g_add = routes_4way[:, 2:3].unsqueeze(-1)   # (B, 1, 1)
      g_aff = routes_4way[:, 3:4].unsqueeze(-1)   # (B, 1, 1)
      # Run 17 (I3): probability-space mixture log(sum_k g_k * softmax(l_k) + eps) so unbounded raw wave logits
      # cannot outvote bounded tree log-probabilities when g_wave ~ 0.08
      p_wave = wave_digit_logits.softmax(axis=-1)
      p_mul = carry_digit_logits.softmax(axis=-1)
      p_add = mod_add_logits.softmax(axis=-1)
      p_aff = mod_aff_logits.softmax(axis=-1)
      if self.inv_linear is not None:
        lin_digit_logits, lin_sign_logits_opt = self.inv_linear.forward(x_global)  # (B, 6, 10), (B, 2)
        lin_digit_logits_opt = lin_digit_logits
        g_lin_opt = routes_4way[:, 4:5]           # (B, 1)
        g_lin = g_lin_opt.unsqueeze(-1)           # (B, 1, 1)
        p_lin = lin_digit_logits.softmax(axis=-1)
        p_mix = g_wave * p_wave + g_mul * p_mul + g_add * p_add + g_aff * p_aff + g_lin * p_lin
      else:
        p_mix = g_wave * p_wave + g_mul * p_mul + g_add * p_add + g_aff * p_aff
      digit_logits = (p_mix + 1e-7).log()
      alu_gate_mean: Optional[Tensor] = (1.0 - routes_4way[:, 0])          # (B,) total non-wave tree usage
      carry_logits_all: Optional[Tensor] = Tensor.stack(*alu_carry_logits_list, dim=1)  # (B, 6, 32)
      carry_probs_all: Optional[Tensor] = Tensor.stack(*alu_carry_probs_list, dim=1)    # (B, 6, 32)
    elif self.carry_alu is not None:
      carry_digit_logits = Tensor.stack(*alu_digit_logits_list, dim=1)  # (B, 6, 10)
      carry_digit_logits_opt = carry_digit_logits
      g_alu = Tensor.stack(*alu_gates, dim=1)                           # (B, 6, 1)
      p_mix = (1.0 - g_alu) * wave_digit_logits.softmax(axis=-1) + g_alu * carry_digit_logits.softmax(axis=-1)
      digit_logits = (p_mix + 1e-7).log()
      alu_gate_mean = g_alu.mean(axis=1).squeeze(-1)  # (B,)
      carry_logits_all = Tensor.stack(*alu_carry_logits_list, dim=1)  # (B, 6, 32)
      carry_probs_all = Tensor.stack(*alu_carry_probs_list, dim=1)    # (B, 6, 32)
    else:
      digit_logits = wave_digit_logits
      alu_gate_mean = None
      carry_logits_all = None
      carry_probs_all = None

    # 7. Calibrated Exit Bookend (global sign logits + digit-certainty calibrated refusal c_exit)
    p_dig = digit_logits.detach().softmax(axis=-1)  # (B, 6, 10)
    max_p = p_dig.max(axis=-1)                      # (B, 6)
    ent = -(p_dig * (p_dig + 1e-7).log()).sum(axis=-1) * (1.0 / math.log(10.0))  # (B, 6) in [0, 1]
    min_max_p = max_p.min(axis=-1, keepdim=True)    # (B, 1) weakest-link digit confidence
    mean_ent = ent.mean(axis=-1, keepdim=True)      # (B, 1)
    cert_feat = Tensor.cat(max_p, ent, min_max_p, mean_ent, dim=-1)  # (B, 14)
    if zero_core_exit_input:
      z_t7 = ComplexTensor(Tensor.zeros_like(tier7_anchor.re), Tensor.zeros_like(tier7_anchor.im))
      z_nb = ComplexTensor(Tensor.zeros_like(notebook.re), Tensor.zeros_like(notebook.im))
      z_nbc = Tensor.zeros_like(nb_c)
      wave_sign_logits, c_exit, c_exit_logit = self.exit_gate(z_t7, z_nb, z_nbc, extra_conf_feat=cert_feat)
    else:
      wave_sign_logits, c_exit, c_exit_logit = self.exit_gate(tier7_anchor, notebook, nb_c, extra_conf_feat=cert_feat)
    if lin_sign_logits_opt is not None and g_lin_opt is not None:
      p_sign_mix = (1.0 - g_lin_opt) * wave_sign_logits.softmax(axis=-1) + g_lin_opt * lin_sign_logits_opt.softmax(axis=-1)
      sign_logits = (p_sign_mix + 1e-7).log()
    else:
      sign_logits = wave_sign_logits

    return {
      "digit_logits": digit_logits,   # (B, 6, 10)
      "sign_logits": sign_logits,     # (B, 2)
      "c_exit": c_exit,               # (B,)
      "c_exit_logit": c_exit_logit,   # (B,)
      "nb_c": nb_c,                   # (B, 6)
      "nb_c_logits": nb_c_logits,     # (B, 6)
      "slot_c_mean": Tensor.stack(*slot_c_probs_list, dim=1),  # (B, 6, 16)
      "coarse_logits": coarse_logits, # (B, 6)
      "op_embed": op_embed,           # (B, op_dim)
      "tier7_anchor": tier7_anchor,
      "final_slots": slots,
      "beat_states": beat_states,
      "alu_gate_mean": alu_gate_mean,
      "routes_4way": routes_4way,
      "carry_logits": carry_logits_all,
      "carry_probs": carry_probs_all,
      "carry_digit_logits": carry_digit_logits_opt,
      "mod_add_logits": mod_add_logits_opt,
      "mod_aff_logits": mod_aff_logits_opt,
      "lin_digit_logits": lin_digit_logits_opt,
      "lin_sign_logits": lin_sign_logits_opt,
    }

  def compute_loss(
    self,
    out: Dict[str, object],
    y_digits: Tensor,
    y_sign: Tensor,
    y_coarse: Tensor,
    op_label: Tensor,
    ortho_wt: float = 0.2,
    sep_wt: float = 0.1,
    coarse_wt: float = 0.15,
    conf_wt: float = 0.5,
    cb_repel_loss_wt: float = 0.25,
    carry_aux_wt: float = 0.0,
    tree_aux_wt: float = 0.0,
    valve_sparse_wt: float = 0.001,
    oracle_carries: Optional[Tensor] = None,
  ) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute unified Day-1 V2.3 training loss with oracle-supervised c_i and Matryoshka Band-0."""
    digit_logits: Tensor = out["digit_logits"]    # type: ignore
    sign_logits: Tensor = out["sign_logits"]      # type: ignore
    c_exit: Tensor = out["c_exit"]                # type: ignore
    c_exit_logit: Tensor = out["c_exit_logit"]    # type: ignore
    nb_c: Tensor = out["nb_c"]                    # type: ignore
    slot_c_all: Tensor = out["slot_c_mean"]       # type: ignore  (B, 6, 16)
    coarse_logits: Tensor = out["coarse_logits"]  # type: ignore
    op_embed: Tensor = out["op_embed"]            # type: ignore
    final_slots: ComplexTensor = out["final_slots"]  # type: ignore

    bsz = y_digits.shape[0]
    digit_ce = digit_logits.reshape(bsz * N_OUT_DIGITS, 10).sparse_categorical_crossentropy(
      y_digits.reshape(bsz * N_OUT_DIGITS)
    )
    sign_ce = sign_logits.sparse_categorical_crossentropy(y_sign)

    # Detached online exact-match oracle targets for calibrated confidence supervision
    pred_digits = digit_logits.detach().argmax(axis=-1)  # (B, 6)
    pred_sign = sign_logits.detach().argmax(axis=-1)     # (B,)
    digit_match = (pred_digits == y_digits).cast(dtypes.float32)  # (B, 6)
    sign_match = (pred_sign == y_sign).cast(dtypes.float32)       # (B,)
    exact_match = (digit_match.sum(axis=-1) == float(N_OUT_DIGITS)).cast(dtypes.float32) * sign_match  # (B,)

    # Exit confidence Brier + light BCE + mild logit L2 regularization (prevents late-run overconfidence)
    exit_conf_loss = (
      confidence_brier_loss(c_exit, exact_match)
      + 0.25 * confidence_bce_loss(c_exit_logit, exact_match)
      + 2e-3 * c_exit_logit.square().mean()
    )
    # Notebook row c_k supervised against per-breath intermediate digit exactness
    nb_conf_loss = confidence_brier_loss(nb_c, digit_match)
    # Cutting Board slot c_i supervised against breath-k intermediate derivation correctness
    slot_target = digit_match.unsqueeze(-1).expand(bsz, self.n_breaths, self.n_slots)
    slot_conf_loss = confidence_brier_loss(slot_c_all, slot_target)

    # Spectral Entry Prism regularizers (Matryoshka Band-0 + orthogonality + operator separation)
    coarse_ce = coarse_logits.sparse_categorical_crossentropy(y_coarse)
    ortho_loss = self.prism.band_orthogonality_loss()
    sep_loss = contrastive_operator_loss(op_embed, op_label)
    cb_repel_loss = self.cutting_board.repulsion_loss(final_slots) if cb_repel_loss_wt > 0.0 else Tensor(0.0, dtype=dtypes.float32)

    # Auxiliary carry grounding strictly on TASK_MUL (non-mul tasks stay conflict-free with g_alu ~ 0.001)
    carry_logits: Optional[Tensor] = out.get("carry_logits")          # type: ignore
    if carry_aux_wt > 0.0 and carry_logits is not None and oracle_carries is not None:
      c_idx = Tensor.arange(carry_logits.shape[-1], device=carry_logits.device, dtype=oracle_carries.dtype).reshape(1, 1, -1)
      target_oh = (oracle_carries.clip(0, carry_logits.shape[-1] - 1).unsqueeze(-1) == c_idx).cast(dtypes.float32)
      nll_mul = -(carry_logits.log_softmax(axis=-1) * target_oh).sum(axis=-1)  # (B, 6)
      mul_mask = (op_label == TASK_MUL).cast(dtypes.float32).unsqueeze(-1)     # (B, 1)
      carry_aux_loss = (nll_mul * mul_mask).sum() / (mul_mask.sum() * float(N_OUT_DIGITS) + 1e-6)
    else:
      carry_aux_loss = Tensor(0.0, dtype=dtypes.float32)

    # Local-growth metabolic cost: carry valve only opens where local surroundings reward it
    alu_gate_mean: Optional[Tensor] = out.get("alu_gate_mean")  # type: ignore
    valve_sparse_loss = (
      alu_gate_mean.mean() if (valve_sparse_wt > 0.0 and alu_gate_mean is not None) else Tensor(0.0, dtype=dtypes.float32)
    )

    # Per-tree task-masked auxiliary road (Run 16A I1 + Run 18 I4 symmetric 4-tree aux):
    # un-gated digit/sign CE on all 4 resonant trees on each tree's own task rows;
    # trees read only x_global / x_rel, so zero gradient enters op_embed or the 5-way router.
    tree_aux_loss = Tensor(0.0, dtype=dtypes.float32)
    if tree_aux_wt > 0.0:
      d_idx = Tensor.arange(10, device=y_digits.device, dtype=y_digits.dtype).reshape(1, 1, 10)
      y_dig_oh = (y_digits.unsqueeze(-1) == d_idx).cast(dtypes.float32)  # (B, 6, 10)
      s_idx = Tensor.arange(2, device=y_sign.device, dtype=y_sign.dtype).reshape(1, 2)
      y_sgn_oh = (y_sign.unsqueeze(-1) == s_idx).cast(dtypes.float32)    # (B, 2)

      carry_dig_logits_t: Optional[Tensor] = out.get("carry_digit_logits")  # type: ignore
      mod_add_logits_t: Optional[Tensor] = out.get("mod_add_logits")        # type: ignore
      mod_aff_logits_t: Optional[Tensor] = out.get("mod_aff_logits")        # type: ignore
      lin_dig_logits_t: Optional[Tensor] = out.get("lin_digit_logits")      # type: ignore
      lin_sgn_logits_t: Optional[Tensor] = out.get("lin_sign_logits")       # type: ignore

      if carry_dig_logits_t is not None:
        m_mul_t = (op_label == TASK_MUL).cast(dtypes.float32)
        nll_mul_d = -(carry_dig_logits_t.log_softmax(axis=-1) * y_dig_oh).sum(axis=-1).mean(axis=-1)
        tree_aux_loss = tree_aux_loss + (nll_mul_d * m_mul_t).sum() / (m_mul_t.sum() + 1e-6)
      if mod_add_logits_t is not None:
        m_add = (op_label == TASK_MOD_ADD).cast(dtypes.float32)
        nll_add = -(mod_add_logits_t.log_softmax(axis=-1) * y_dig_oh).sum(axis=-1).mean(axis=-1)
        tree_aux_loss = tree_aux_loss + (nll_add * m_add).sum() / (m_add.sum() + 1e-6)
      if mod_aff_logits_t is not None:
        m_aff = (op_label == TASK_MOD_AFFINE).cast(dtypes.float32)
        nll_aff = -(mod_aff_logits_t.log_softmax(axis=-1) * y_dig_oh).sum(axis=-1).mean(axis=-1)
        tree_aux_loss = tree_aux_loss + (nll_aff * m_aff).sum() / (m_aff.sum() + 1e-6)
      if lin_dig_logits_t is not None and lin_sgn_logits_t is not None:
        m_lin = (op_label == TASK_LINEAR_EQ).cast(dtypes.float32)
        nll_lin_d = -(lin_dig_logits_t.log_softmax(axis=-1) * y_dig_oh).sum(axis=-1).mean(axis=-1)
        nll_lin_s = -(lin_sgn_logits_t.log_softmax(axis=-1) * y_sgn_oh).sum(axis=-1)
        tree_aux_loss = tree_aux_loss + ((nll_lin_d + 0.25 * nll_lin_s) * m_lin).sum() / (m_lin.sum() + 1e-6)

    total = (
      digit_ce
      + 0.25 * sign_ce
      + conf_wt * (exit_conf_loss + 0.5 * nb_conf_loss + 0.25 * slot_conf_loss)
      + coarse_wt * coarse_ce
      + ortho_wt * ortho_loss
      + sep_wt * sep_loss
      + cb_repel_loss_wt * cb_repel_loss
      + carry_aux_wt * carry_aux_loss
      + tree_aux_wt * tree_aux_loss
      + valve_sparse_wt * valve_sparse_loss
    )
    return total, {
      "total": total,
      "digit_ce": digit_ce,
      "sign_ce": sign_ce,
      "exit_conf": exit_conf_loss,
      "coarse_ce": coarse_ce,
      "ortho": ortho_loss,
      "sep": sep_loss,
      "cb_repel": cb_repel_loss,
      "carry_aux": carry_aux_loss,
      "tree_aux": tree_aux_loss,
      "valve_sparse": valve_sparse_loss,
    }

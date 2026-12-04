"""Strict parameter-matched 24-step Looped Transformer Baseline for Section 4 Falsification.

Matches the Day-1 V2.3 Wave Solver on:
  - Identical inputs (x_global, x_premises, x_rel) & mixed-length little-endian splits
  - Identical 6 breaths x 4 beats = 24-step unroll (4 step-specific blocks weight-tied across breaths)
  - Identical periodic T8 beat phase conditioning (shift-equivariant across breaths, no abs k leakage)
  - Identical memory slots (4 premise tokens + 16 scratch tokens + 6-row append-only readout buffer)
  - Identical shared shift-equivariant digit readout head + calibrated exit sign & confidence head
  - Identical parameter count (within ~1% via match_baseline_dims)
  - Identical optimizer budget (RealMuon on 2D weights + AdamW on 1D/input/head weights)
"""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Sequence, Tuple
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave.clock import TemporalClock
from mycelium.wave.optim import ComplexCoupledAdamW
from mycelium.wave.memory import confidence_brier_loss, confidence_bce_loss
from mycelium.wave.arith_data import (
  GLOBAL_DIM,
  PREMISE_DIM,
  REL_DIM,
  N_OUT_DIGITS,
  TASK_MUL,
)
from mycelium.wave.carry_alu import CARRY_STATES


def _rms_norm(x: Tensor, gain: Tensor, eps: float = 1e-6) -> Tensor:
  rms = (x.square().mean(axis=-1, keepdim=True) + eps).sqrt()
  return (x / rms) * gain


def _real_newton_schulz(g: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
  """Quintic Newton-Schulz orthogonalization matching ComplexMuon for strict optimizer parity."""
  m, n = g.shape
  transposed = m > n
  x = g.T if transposed else g
  frob = (x.square().sum() + eps * eps).sqrt()
  x = x / frob
  a, b, c = 3.4445, -4.7750, 2.0315
  for _ in range(steps):
    a_mat = (x @ x.T).contiguous()
    b_mat = (a_mat * b + (a_mat @ a_mat).contiguous() * c).contiguous()
    x = (x * a + (b_mat @ x).contiguous()).contiguous()
  return x.T if transposed else x


def _real_newton_schulz_batched(g: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
  """Batched quintic Newton-Schulz orthogonalization on (G, m, n) with m <= n."""
  frob = (g.square().sum(axis=(-2, -1), keepdim=True) + eps * eps).sqrt()
  x = (g / frob).contiguous()
  a, b, c = 3.4445, -4.7750, 2.0315
  for _ in range(steps):
    a_mat = (x @ x.transpose(-1, -2)).contiguous()
    b_mat = (a_mat * b + (a_mat @ a_mat).contiguous() * c).contiguous()
    x = (x * a + (b_mat @ x).contiguous()).contiguous()
  return x


class RealMuon:
  """@TinyJit-safe real-valued Muon matching ComplexMuon hyperparameters for strict baseline parity."""

  def __init__(
    self,
    params: Sequence[Tensor],
    lr: float = 1.5e-2,
    momentum: float = 0.95,
    ns_steps: int = 5,
    weight_decay: float = 0.0,
    nesterov: bool = True,
  ):
    self.params: List[Tensor] = list(params)
    self.lr = lr
    self.lr_t = Tensor([lr], dtype=dtypes.float32).realize()
    self.momentum = momentum
    self.ns_steps = ns_steps
    self.weight_decay = weight_decay
    self.nesterov = nesterov
    self.bufs: List[Tensor] = [Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in self.params]

  def set_lr(self, lr: float):
    self.lr = float(lr)
    self.lr_t.assign(Tensor([self.lr], dtype=dtypes.float32)).realize()

  def zero_grad(self):
    for p in self.params:
      p.grad = None

  def grad_tensors(self) -> List[Tensor]:
    return [p.grad for p in self.params if p.grad is not None]

  def step(self, realize: bool = True) -> List[Tensor]:
    to_realize: List[Tensor] = []
    groups: dict = {}
    for i, p in enumerate(self.params):
      if p.grad is None:
        continue
      g = p.grad.detach()
      buf = (self.bufs[i] * self.momentum + g).contiguous()
      self.bufs[i].assign(buf)
      to_realize.append(self.bufs[i])
      upd_in = (g + buf * self.momentum) if self.nesterov else buf
      m, n = p.shape
      transposed = m > n
      canon = upd_in.T if transposed else upd_in
      groups.setdefault(canon.shape, []).append((i, p, canon, transposed))

    for _, items in groups.items():
      if len(items) == 1:
        _, p, canon, transposed = items[0]
        orth = _real_newton_schulz(canon, steps=self.ns_steps)
        orth_list = [orth.T if transposed else orth]
      else:
        stacked = Tensor.stack(*[it[2] for it in items], dim=0)
        orth_b = _real_newton_schulz_batched(stacked, steps=self.ns_steps)
        orth_list = [
          orth_b[idx_g].T if transposed else orth_b[idx_g]
          for idx_g, (_, _, _, transposed) in enumerate(items)
        ]

      for (_, p, _, _), orth in zip(items, orth_list):
        scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
        step_lr = self.lr_t * scale
        if self.weight_decay != 0.0:
          new_p = p.detach() * (1.0 - self.lr_t * self.weight_decay) - orth * step_lr
        else:
          new_p = p.detach() - orth * step_lr
        p.assign(new_p)
        to_realize.append(p)

    if realize and to_realize:
      Tensor.realize(*to_realize)
    return to_realize


class RealLinear:
  """Minimal real linear layer matching ComplexLinear conventions."""

  def __init__(self, in_features: int, out_features: int, bias: bool = True):
    scale = 1.0 / math.sqrt(in_features)
    self.weight = (Tensor.randn(out_features, in_features, dtype=dtypes.float32) * scale).contiguous()
    self.weight.requires_grad = True
    self.bias: Optional[Tensor] = (
      Tensor.zeros(out_features, dtype=dtypes.float32, requires_grad=True) if bias else None
    )

  def __call__(self, x: Tensor) -> Tensor:
    y = x @ self.weight.T
    if self.bias is not None:
      y = y + self.bias
    return y


class TransformerStepBlock:
  """One beat of Pre-LN Multi-Head Cross-Attention + SwiGLU FFN with T8 periodic phase conditioning."""

  def __init__(self, d_model: int, d_ff: int, n_heads: int = 4):
    assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
    self.d_model = d_model
    self.d_ff = d_ff
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads

    # T8 sinusoidal beat conditioning (cos, sin) -> d_model shift
    self.t8_proj = RealLinear(2, d_model, bias=False)

    # Pre-LN Multi-Head Cross-Attention from state h into [premises (4), scratch (16)]
    self.ln1_q = Tensor.ones(d_model, dtype=dtypes.float32, requires_grad=True)
    self.ln1_m = Tensor.ones(d_model, dtype=dtypes.float32, requires_grad=True)
    self.q_proj = RealLinear(d_model, d_model, bias=True)
    self.k_proj = RealLinear(d_model, d_model, bias=True)
    self.v_proj = RealLinear(d_model, d_model, bias=True)
    self.o_proj = RealLinear(d_model, d_model, bias=True)

    # Pre-LN SwiGLU FFN
    self.ln2 = Tensor.ones(d_model, dtype=dtypes.float32, requires_grad=True)
    self.w_gate = RealLinear(d_model, d_ff, bias=True)
    self.w_up = RealLinear(d_model, d_ff, bias=True)
    self.w_down = RealLinear(d_ff, d_model, bias=True)

  def muon_params(self) -> List[Tensor]:
    return [
      self.q_proj.weight,
      self.k_proj.weight,
      self.v_proj.weight,
      self.o_proj.weight,
      self.w_gate.weight,
      self.w_up.weight,
      self.w_down.weight,
    ]

  def no_decay_params(self) -> List[Tensor]:
    out = [self.ln1_q, self.ln1_m, self.ln2]
    for layer in (self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.w_gate, self.w_up, self.w_down):
      if layer.bias is not None:
        out.append(layer.bias)
    return out

  def __call__(self, h: Tensor, mem: Tensor, t8_vec: Tensor) -> Tensor:
    bsz = h.shape[0]
    m_len = mem.shape[1]

    # Periodic T8 beat conditioning
    h = h + self.t8_proj(t8_vec)

    # Multi-Head Cross-Attention: q (B, H, 1, Dh) vs k, v (B, H, M, Dh)
    qn = _rms_norm(h, self.ln1_q)
    mn = _rms_norm(mem, self.ln1_m)
    q = self.q_proj(qn).reshape(bsz, 1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
    k = self.k_proj(mn).reshape(bsz, m_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
    v = self.v_proj(mn).reshape(bsz, m_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

    scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))  # (B, H, 1, M)
    attn = scores.softmax(axis=-1)
    ctx = (attn @ v).permute(0, 2, 1, 3).reshape(bsz, self.d_model)
    h = h + self.o_proj(ctx)

    # SwiGLU FFN
    hn = _rms_norm(h, self.ln2)
    gate = self.w_gate(hn).silu()
    up = self.w_up(hn)
    h = (h + self.w_down(gate * up)).contiguous()
    return h


class LoopedTransformerBaseline:
  """Parameter-matched 24-step (6 breaths x 4 steps) Looped Transformer Baseline."""

  def __init__(
    self,
    in_dim: int = GLOBAL_DIM,
    premise_dim: int = PREMISE_DIM,
    rel_dim: int = REL_DIM,
    d_model: int = 104,
    d_ff: int = 144,
    n_heads: int = 4,
    n_breaths: int = 6,
    beats_per_breath: int = 4,
    n_premises: int = 4,
    n_slots: int = 16,
  ):
    self.d_model = d_model
    self.d_ff = d_ff
    self.n_heads = n_heads
    self.n_breaths = n_breaths
    self.beats_per_breath = beats_per_breath
    self.total_beats = n_breaths * beats_per_breath
    self.n_premises = n_premises
    self.n_slots = n_slots

    # Identical T8 periodic clock (45 deg / beat, period 8 = 2 breaths)
    self.clock = TemporalClock(n_breaths=n_breaths, beats_per_breath=beats_per_breath, fast_clock=8)
    self._t8_vecs: List[Tensor] = []
    for t in range(self.total_beats):
      _, r8 = self.clock.angles_rad(t)
      self._t8_vecs.append(Tensor([[math.cos(r8), math.sin(r8)]], dtype=dtypes.float32).realize())

    # Entry embeddings
    self.entry_proj = RealLinear(in_dim, d_model, bias=True)
    self.prem_proj = RealLinear(premise_dim, d_model, bias=True)
    self.rel_proj = RealLinear(rel_dim, d_model, bias=True)

    # 16 learned working-memory scratch tokens + write projection
    self.slot_seed = (Tensor.randn(1, n_slots, d_model, dtype=dtypes.float32) * 0.2).contiguous()
    self.slot_seed.requires_grad = True
    self.slot_write = RealLinear(d_model, d_model, bias=True)
    self.slot_c_head = RealLinear(d_model, 1, bias=True)

    # 4 step-specific Transformer blocks weight-tied across all 6 breaths (24 steps)
    self.steps: List[TransformerStepBlock] = [
      TransformerStepBlock(d_model=d_model, d_ff=d_ff, n_heads=n_heads)
      for _ in range(beats_per_breath)
    ]

    # Append-only 6-row readout buffer confidence head + shared shift-equivariant digit & carry heads
    self.nb_c_head = RealLinear(d_model, 1, bias=True)
    self.digit_head = RealLinear(d_model, 10, bias=True)
    self.carry_head = RealLinear(d_model, CARRY_STATES, bias=True)

    # Global exit head matching CalibratedExitGate input structure: [h_init, nb_flat, nb_c]
    exit_in = d_model * (1 + n_breaths) + n_breaths
    self.sign_head = RealLinear(exit_in, 2, bias=True)
    self.conf_head = RealLinear(exit_in, 1, bias=True)

  def count_parameters(self) -> int:
    seen = set()
    total = 0
    for p in get_parameters(self):
      if id(p) not in seen:
        seen.add(id(p))
        total += int(p.numel())
    return total

  def build_optimizers(
    self,
    muon_lr: float = 1.5e-2,
    adam_lr: float = 2.5e-3,
    weight_decay: float = 1e-2,
  ) -> Tuple[RealMuon, ComplexCoupledAdamW]:
    """Partition ALL baseline parameters cleanly into RealMuon (2D step weights) + AdamW."""
    muon_params: List[Tensor] = [self.slot_write.weight]
    no_decay: List[Tensor] = [
      self.slot_seed,
      self.entry_proj.bias,
      self.prem_proj.bias,
      self.rel_proj.bias,
      self.slot_write.bias,
      self.slot_c_head.bias,
      self.nb_c_head.bias,
      self.digit_head.bias,
      self.carry_head.bias,
      self.sign_head.bias,
      self.conf_head.bias,
    ]
    no_decay = [t for t in no_decay if t is not None]

    for blk in self.steps:
      muon_params.extend(blk.muon_params())
      no_decay.extend(blk.no_decay_params())

    assigned = {id(p) for p in muon_params} | {id(p) for p in no_decay}
    decay_real = [p for p in get_parameters(self) if id(p) not in assigned]

    opt_muon = RealMuon(muon_params, lr=muon_lr, momentum=0.95, ns_steps=5, weight_decay=0.0)
    opt_adam = ComplexCoupledAdamW(
      complex_params=(),
      real_params=decay_real,
      no_decay_params=no_decay,
      lr=adam_lr,
      b1=0.9,
      b2=0.99,
      weight_decay=weight_decay,
    )
    return opt_muon, opt_adam

  def forward(
    self,
    x_global: Tensor,
    x_premises: Tensor,
    x_rel: Tensor,
    beat_probes: Optional[List[Tensor]] = None,
    capture_beats: bool = False,
  ) -> Dict[str, object]:
    bsz = x_global.shape[0]
    h_init = self.entry_proj(x_global)  # (B, d_model)
    h = h_init
    premises = self.prem_proj(x_premises.reshape(bsz * self.n_premises, -1)).reshape(
      bsz, self.n_premises, self.d_model
    )
    slots = self.slot_seed.expand(bsz, self.n_slots, self.d_model)

    nb_rows: List[Tensor] = []
    slot_c_list: List[Tensor] = []
    beat_states: List[Tensor] = []

    for k in range(self.n_breaths):
      h = h + self.rel_proj(x_rel[:, k, :])
      mem = Tensor.cat(premises, slots, dim=1)  # (B, 20, d_model)

      for b in range(self.beats_per_breath):
        beat_idx = k * self.beats_per_breath + b
        h = self.steps[b](h, mem, self._t8_vecs[beat_idx])
        if beat_probes is not None:
          h = h + beat_probes[beat_idx]
        if capture_beats:
          beat_states.append(h)

      # End-of-breath scratch memory write + soft confidence gating
      w_scores = (slots * h.unsqueeze(1)).sum(axis=-1) * (1.0 / math.sqrt(self.d_model))
      w_write = w_scores.softmax(axis=-1).unsqueeze(-1)  # (B, 16, 1)
      cand = self.slot_write(h).unsqueeze(1)
      slots = slots * (1.0 - 0.5 * w_write) + cand * (0.5 * w_write)
      slot_c = self.slot_c_head(slots).squeeze(-1).sigmoid()  # (B, 16)
      slots = (slots * (0.15 + 0.85 * slot_c).unsqueeze(-1)).contiguous()
      slot_c_list.append(slot_c)

      nb_rows.append(h)

    nb = Tensor.stack(*nb_rows, dim=1)  # (B, 6, d_model)
    nb_c = self.nb_c_head(nb.reshape(bsz * self.n_breaths, self.d_model)).reshape(
      bsz, self.n_breaths
    ).sigmoid()
    digit_logits = self.digit_head(nb.reshape(bsz * self.n_breaths, self.d_model)).reshape(
      bsz, self.n_breaths, 10
    )
    carry_logits = self.carry_head(nb.reshape(bsz * self.n_breaths, self.d_model)).reshape(
      bsz, self.n_breaths, CARRY_STATES
    )

    exit_feat = Tensor.cat(h_init, nb.reshape(bsz, -1), nb_c, dim=-1)
    sign_logits = self.sign_head(exit_feat)
    c_exit_logit = self.conf_head(exit_feat).squeeze(-1)
    c_exit = c_exit_logit.sigmoid()

    return {
      "digit_logits": digit_logits,
      "carry_logits": carry_logits,
      "sign_logits": sign_logits,
      "c_exit": c_exit,
      "c_exit_logit": c_exit_logit,
      "nb_c": nb_c,
      "slot_c_mean": Tensor.stack(*slot_c_list, dim=1),
      "beat_states": beat_states,
    }

  def compute_loss(
    self,
    out: Dict[str, object],
    y_digits: Tensor,
    y_sign: Tensor,
    conf_wt: float = 0.5,
    carry_aux_wt: float = 0.0,
    op_label: Optional[Tensor] = None,
    oracle_carries: Optional[Tensor] = None,
  ) -> Tuple[Tensor, Dict[str, Tensor]]:
    digit_logits: Tensor = out["digit_logits"]  # type: ignore
    sign_logits: Tensor = out["sign_logits"]    # type: ignore
    c_exit: Tensor = out["c_exit"]              # type: ignore
    c_exit_logit: Tensor = out["c_exit_logit"]  # type: ignore
    nb_c: Tensor = out["nb_c"]                  # type: ignore
    slot_c_all: Tensor = out["slot_c_mean"]     # type: ignore

    bsz = y_digits.shape[0]
    digit_ce = digit_logits.reshape(bsz * N_OUT_DIGITS, 10).sparse_categorical_crossentropy(
      y_digits.reshape(bsz * N_OUT_DIGITS)
    )
    sign_ce = sign_logits.sparse_categorical_crossentropy(y_sign)

    pred_digits = digit_logits.detach().argmax(axis=-1)
    pred_sign = sign_logits.detach().argmax(axis=-1)
    digit_match = (pred_digits == y_digits).cast(dtypes.float32)
    sign_match = (pred_sign == y_sign).cast(dtypes.float32)
    exact_match = (digit_match.sum(axis=-1) == float(N_OUT_DIGITS)).cast(dtypes.float32) * sign_match

    exit_conf_loss = confidence_brier_loss(c_exit, exact_match) + 0.25 * confidence_bce_loss(c_exit_logit, exact_match)
    nb_conf_loss = confidence_brier_loss(nb_c, digit_match)
    slot_target = digit_match.unsqueeze(-1).expand(bsz, self.n_breaths, self.n_slots)
    slot_conf_loss = confidence_brier_loss(slot_c_all, slot_target)

    carry_logits: Optional[Tensor] = out.get("carry_logits")  # type: ignore
    if carry_aux_wt > 0.0 and carry_logits is not None and oracle_carries is not None and op_label is not None:
      log_p = carry_logits.log_softmax(axis=-1)
      c_idx = Tensor.arange(carry_logits.shape[-1], device=carry_logits.device, dtype=oracle_carries.dtype).reshape(1, 1, -1)
      target_oh = (oracle_carries.clip(0, carry_logits.shape[-1] - 1).unsqueeze(-1) == c_idx).cast(dtypes.float32)
      nll = -(log_p * target_oh).sum(axis=-1)
      mul_mask = (op_label == TASK_MUL).cast(dtypes.float32).unsqueeze(-1)
      nonmul_mask = 1.0 - mul_mask
      mul_ce = (nll * mul_mask).sum() / (mul_mask.sum() * float(N_OUT_DIGITS) + 1e-6)
      nonmul_ce = (nll * nonmul_mask).sum() / (nonmul_mask.sum() * float(N_OUT_DIGITS) + 1e-6)
      carry_aux_loss = mul_ce + 0.25 * nonmul_ce
    else:
      carry_aux_loss = Tensor(0.0, dtype=dtypes.float32)

    total = (
      digit_ce
      + 0.25 * sign_ce
      + conf_wt * (exit_conf_loss + 0.5 * nb_conf_loss + 0.25 * slot_conf_loss)
      + carry_aux_wt * carry_aux_loss
    )
    return total, {
      "total": total,
      "digit_ce": digit_ce,
      "sign_ce": sign_ce,
      "exit_conf": exit_conf_loss,
      "carry_aux": carry_aux_loss,
    }


def match_baseline_dims(target_params: int, n_heads: int = 4) -> Tuple[int, int]:
  """Select (d_model, d_ff) for LoopedTransformerBaseline matching target_params within <1%."""
  best_pair = (96, 128)
  best_err = float("inf")
  # Analytical exact param count for LoopedTransformerBaseline (n_breaths=6, beats=4, n_slots=16)
  for d in range(64, 256, n_heads):
    for ff in range(d, 3 * d + 1, 8):
      # Entry + prem + rel + slot_seed + slot_write + slot_c + nb_c + digit + carry + exit(sign+conf)
      p_fixed = (
        (GLOBAL_DIM * d + d)
        + (PREMISE_DIM * d + d)
        + (REL_DIM * d + d)
        + (16 * d)
        + (d * d + d)
        + (d + 1)
        + (d + 1)
        + (d * 10 + 10)
        + (d * CARRY_STATES + CARRY_STATES)
        + ((7 * d + 6) * 2 + 2)
        + ((7 * d + 6) * 1 + 1)
      )
      # 4 TransformerStepBlocks: t8(2*d) + 3*ln(3*d) + 4*attn(4*(d*d+d)) + 3*ffn(3*d*ff + 2*ff + d)
      p_step = (2 * d) + (3 * d) + 4 * (d * d + d) + (3 * d * ff + 2 * ff + d)
      total = p_fixed + 4 * p_step
      err = abs(total - target_params)
      if err < best_err:
        best_err = err
        best_pair = (d, ff)
  return best_pair

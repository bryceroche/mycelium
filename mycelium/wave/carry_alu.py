"""Differentiable Discrete Base-10 Carry / ALU Register for Mycelium Wave (V2.3).

Implements the photonic-electronic split proven necessary by Section 4 Runs 1-3:
  - Continuous Wave Core (Run 2 conservative MZI + Strang + CuttingBoard + Notebook)
    handles global interference, multi-step algebra, and calibrated confidence.
  - DiscreteCarryALU maintains an exact base-10 discrete carry register r_k over
    {0, 1, ..., 31} across breaths k = 0..5 (little-endian), decoupled from wave AGC.

At each breath k:
  1. Digital -> Wave: embeds discrete carry-in r_k (B, 32) into the complex wave state z.
  2. Wave -> Digital: after Beat 4 settles, decodes a local column contribution
     (u_ones in {0..9}, u_tens in {0..24}) from the complex wave state z.
  3. Exact Differentiable Base-10 Ripple Adder (pure tensor contractions, zero STE):
       sum_ones = u_ones + (r_k mod 10)  ->  digit_k = sum_ones mod 10, b_carry = sum_ones // 10
       r_{k+1}  = u_tens + (r_k // 10) + b_carry   (in {0..28} <= 31, exact zero overflow)
  4. Learned soft gate g_alu in [0, 1] blends the discrete ALU digit distribution with
     the continuous T6-unwrapped Notebook readout so non-carry tasks (e.g., a*x+b=c,
     modular arithmetic) use the continuous wave core freely.

Zero task-specific formulas are hardcoded; supervision uses only final-answer digits.
"""
from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np
from tinygrad import Tensor, Device, dtypes
from mycelium.wave.complex_tensor import ComplexTensor

CARRY_STATES = 32   # Discrete carry register values 0..31 (max 3x3 mul carry is 26 < 32)
LOCAL_ONES = 10     # Local column contribution mod 10: {0..9}
LOCAL_TENS = 25     # Local column contribution // 10: {0..24} (covers 9*9*3 = 243 <= 249)

_TABLE_CACHE: dict = {}


def _get_base10_tables(device: str) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Return pre-realized universal base-10 transition tables on `device` (excluded from get_parameters)."""
  if device not in _TABLE_CACHE:
    c_ones_np, c_tens_np, add_dig_np, add_carry_np, tens_conv_np = _build_base10_tables()
    init_carry = np.zeros((1, CARRY_STATES), dtype=np.float32)
    init_carry[0, 0] = 1.0
    _TABLE_CACHE[device] = (
      Tensor(c_ones_np, device=device, requires_grad=False).realize(),
      Tensor(c_tens_np, device=device, requires_grad=False).realize(),
      Tensor(add_dig_np, device=device, requires_grad=False).realize(),
      Tensor(add_carry_np, device=device, requires_grad=False).realize(),
      Tensor(tens_conv_np, device=device, requires_grad=False).realize(),
      Tensor(init_carry, device=device, requires_grad=False).realize(),
    )
  return _TABLE_CACHE[device]


def _build_base10_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Precompute exact deterministic base-10 addition/carry transition tables."""
  c_ones = np.zeros((CARRY_STATES, LOCAL_ONES), dtype=np.float32)
  c_tens = np.zeros((CARRY_STATES, 4), dtype=np.float32)
  for c in range(CARRY_STATES):
    c_ones[c, c % 10] = 1.0
    c_tens[c, c // 10] = 1.0

  add_dig = np.zeros((LOCAL_ONES * LOCAL_ONES, LOCAL_ONES), dtype=np.float32)
  add_carry = np.zeros((LOCAL_ONES * LOCAL_ONES, 1), dtype=np.float32)
  for i in range(LOCAL_ONES):
    for j in range(LOCAL_ONES):
      s = i + j
      add_dig[i * LOCAL_ONES + j, s % 10] = 1.0
      if s >= 10:
        add_carry[i * LOCAL_ONES + j, 0] = 1.0

  # Combine u_tens (0..24) + c_tens (0..3) + b_carry (0..1) -> r_next (0..28 < 32)
  tens_conv = np.zeros((LOCAL_TENS * 8, CARRY_STATES), dtype=np.float32)
  for ut in range(LOCAL_TENS):
    for ct in range(4):
      for bc in range(2):
        idx = ut * 8 + (ct * 2 + bc)
        out = min(ut + ct + bc, CARRY_STATES - 1)
        tens_conv[idx, out] = 1.0

  return c_ones, c_tens, add_dig, add_carry, tens_conv


class DiscreteCarryALU:
  """Small, differentiable base-10 carry register coupled bidirectionally to WaveV23Solver."""

  def __init__(self, dim: int, op_dim: int, hidden_dim: int = 64):
    self.dim = dim
    self.op_dim = op_dim
    self.hidden_dim = hidden_dim

    # Pre-warm universal base-10 tables on active device (stored in module cache, not self.__dict__)
    _get_base10_tables(Device.DEFAULT)

    # 1. Digital -> Wave: complex carry-in embedding (32 -> D complex)
    c_scale = 0.5 / math.sqrt(dim)
    self.carry_in_re = (Tensor.randn(CARRY_STATES, dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.carry_in_im = (Tensor.randn(CARRY_STATES, dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.carry_in_re.requires_grad = True
    self.carry_in_im.requires_grad = True

    # 2. Wave -> Digital: lightweight 2-layer decoder from beat-4 wave state [z.re, z.im] -> (u_ones, u_tens)
    in_w = 2 * dim
    s1 = 1.0 / math.sqrt(in_w)
    s2 = 1.0 / math.sqrt(hidden_dim)
    self.dec_w1 = (Tensor.randn(in_w, hidden_dim, dtype=dtypes.float32) * s1).contiguous()
    self.dec_b1 = Tensor.zeros(hidden_dim, dtype=dtypes.float32, requires_grad=True)
    self.dec_w2 = (Tensor.randn(hidden_dim, LOCAL_ONES + LOCAL_TENS, dtype=dtypes.float32) * s2).contiguous()
    self.dec_b2 = Tensor.zeros(LOCAL_ONES + LOCAL_TENS, dtype=dtypes.float32, requires_grad=True)
    self.dec_w1.requires_grad = True
    self.dec_w2.requires_grad = True

    # 3. Learned soft ALU gate g_alu in [0, 1] from [op_embed, z.re, z.im]
    g_in = op_dim + 2 * dim
    self.gate_w = (Tensor.randn(g_in, 1, dtype=dtypes.float32) * (1.0 / math.sqrt(g_in))).contiguous()
    self.gate_b = Tensor.zeros(1, dtype=dtypes.float32, requires_grad=True)
    self.gate_w.requires_grad = True

  def no_decay_params(self) -> List[Tensor]:
    return [self.dec_b1, self.dec_b2, self.gate_b]

  def init_register(self, batch_size: int) -> Tensor:
    """Exact one-hot zero carry register r_0 = e_0 of shape (B, 32)."""
    _, _, _, _, _, init_carry = _get_base10_tables(self.dec_w1.device)
    return init_carry.expand(batch_size, CARRY_STATES)

  def embed_carry(self, r_k: Tensor) -> ComplexTensor:
    """Project discrete carry distribution r_k (B, 32) into complex wave injection (B, D)."""
    return ComplexTensor(r_k @ self.carry_in_re, r_k @ self.carry_in_im)

  def exact_base10_add(
    self,
    u_ones: Tensor,
    u_tens: Tensor,
    r_k: Tensor,
  ) -> Tuple[Tensor, Tensor]:
    """Exact differentiable base-10 ripple addition on probability distributions.

    Args:
      u_ones: (B, 10) probability distribution over local column ones digit {0..9}
      u_tens: (B, 25) probability distribution over local column tens overflow {0..24}
      r_k:    (B, 32) probability distribution over discrete carry-in {0..31}

    Returns:
      (p_digit (B, 10), r_next (B, 32))
    """
    c_ones_map, c_tens_map, add_dig_mat, add_carry_vec, tens_conv_mat, _ = _get_base10_tables(u_ones.device)
    bsz = u_ones.shape[0]
    c_ones = r_k @ c_ones_map  # (B, 10)
    c_tens = r_k @ c_tens_map  # (B, 4)

    # Exact convolution on ones digit + carry bit
    joint_ones = (u_ones.unsqueeze(2) * c_ones.unsqueeze(1)).reshape(bsz, LOCAL_ONES * LOCAL_ONES)
    p_digit = (joint_ones @ add_dig_mat).contiguous()      # (B, 10)
    p_bc1 = (joint_ones @ add_carry_vec).clip(0.0, 1.0)    # (B, 1)
    p_bc = Tensor.cat(1.0 - p_bc1, p_bc1, dim=-1)          # (B, 2)

    # Exact discrete addition u_tens + c_tens + b_carry -> r_next (B, 32)
    p_ct_bc = (c_tens.unsqueeze(2) * p_bc.unsqueeze(1)).reshape(bsz, 8)
    joint_tens = (u_tens.unsqueeze(2) * p_ct_bc.unsqueeze(1)).reshape(bsz, LOCAL_TENS * 8)
    r_next = (joint_tens @ tens_conv_mat).contiguous()     # (B, 32)
    return p_digit, r_next

  def step(
    self,
    z: ComplexTensor,
    op_embed: Tensor,
    r_k: Tensor,
  ) -> Tuple[Tensor, Tensor, Tensor]:
    """Execute one breath of the Discrete Carry ALU at Beat 4.

    Returns:
      (p_digit_alu (B, 10), r_next (B, 32), g_alu (B, 1))
    """
    z_feat = Tensor.cat(z.re, z.im, dim=-1)  # (B, 2D)
    h = (z_feat @ self.dec_w1 + self.dec_b1).silu()
    logits = h @ self.dec_w2 + self.dec_b2
    u_ones = logits[:, :LOCAL_ONES].softmax(axis=-1)
    u_tens = logits[:, LOCAL_ONES:].softmax(axis=-1)

    p_digit_alu, r_next = self.exact_base10_add(u_ones, u_tens, r_k)
    g_alu = (Tensor.cat(op_embed, z_feat, dim=-1) @ self.gate_w + self.gate_b).sigmoid()
    return p_digit_alu, r_next, g_alu

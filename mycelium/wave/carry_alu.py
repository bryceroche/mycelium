"""Gated Keyed Discrete Carry Register for Mycelium Wave (V2.3 — Run 5 / Option 2).

Replaces Run 4's blurry probability convolution (which had a zero-gradient saddle when
convolving with a uniform initial carry) with sharp, compressed, keyed message passing:

  - Continuous Wave Core (Run 2 conservative MZI + Strang + CuttingBoard + Notebook)
    handles global map navigation, multi-step algebra, and calibrated confidence,
    running 100% unchoked from Step 1.
  - DiscreteCarryALU maintains a compressed discrete-keyed carry packet r_k over
    K = 32 keys across breaths k = 0..5 (little-endian), decoupled from wave AGC.

At each breath k:
  1. Digital -> Wave: embeds discrete carry-in key distribution r_k (B, 32) gently
     into the complex wave state z before the 4 beats run.
  2. Wave -> Digital (at Beat 4): reads RMS-normalized wave state [z_norm.re, z_norm.im]
     together with the previous carry key message (r_k @ carry_keys) and computes:
       - carry_logits_next (B, 32) -> sharpened discrete carry packet
           r_{k+1} = softmax(carry_logits_next * sharpness)
       - carry_digit_logits (B, 10) -> direct logit-space digit correction
       - g_alu (B, 1) -> learned valve in [0, 1] initialized clearly closed
           (gate_b = -3.5 -> ~2.9%) so Run 2's wave turbine spools up unchoked.
  3. Logit-space residual coupling in WaveV23Solver:
       digit_logits = wave_digit_logits + g_alu * carry_digit_logits

Zero task-specific formulas and zero extra carry labels by default (carry_aux_wt=0.0).
Optional --carry-aux-wt > 0 supervises carry_logits_next directly as Option 1 backup.
"""
from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np
from tinygrad import Tensor, Device, dtypes
from mycelium.wave.complex_tensor import ComplexTensor

CARRY_STATES = 32   # Discrete carry keys 0..31 (covers max 3x3 mul carry = 26 < 32)
KEY_DIM = 32        # Compressed carry key message width

_INIT_CARRY_CACHE: dict = {}


def _get_init_carry(device: str) -> Tensor:
  """Return pre-realized exact one-hot zero carry e_0 on `device` (excluded from get_parameters)."""
  if device not in _INIT_CARRY_CACHE:
    init_carry = np.zeros((1, CARRY_STATES), dtype=np.float32)
    init_carry[0, 0] = 1.0
    _INIT_CARRY_CACHE[device] = Tensor(init_carry, device=device, requires_grad=False).realize()
  return _INIT_CARRY_CACHE[device]


def _rms_norm_complex_feat(z: ComplexTensor, eps: float = 1e-6) -> Tensor:
  """Return AGC-decoupled normalized [z.re, z.im] of shape (B, 2D)."""
  rms = (z.abs2().mean(axis=-1, keepdim=True) + eps).sqrt()
  return Tensor.cat(z.re / rms, z.im / rms, dim=-1)


class DiscreteCarryALU:
  """Gated, compressed, keyed discrete carry register coupled in logit space to WaveV23Solver."""

  def __init__(
    self,
    dim: int,
    op_dim: int,
    hidden_dim: int = 64,
    key_dim: int = KEY_DIM,
    gate_bias_init: float = -3.5,
    init_sharpness: float = 1.5,
  ):
    self.dim = dim
    self.op_dim = op_dim
    self.hidden_dim = hidden_dim
    self.key_dim = key_dim
    self.gate_bias_init = float(gate_bias_init)

    # Pre-warm e_0 constant on active device (module cache, outside self.__dict__)
    _get_init_carry(Device.DEFAULT)

    # 1. Compressed carry key codebook (32 discrete keys -> key_dim message)
    self.carry_keys = (Tensor.randn(CARRY_STATES, key_dim, dtype=dtypes.float32) * 0.7).contiguous()
    self.carry_keys.requires_grad = True

    # 2. Digital -> Wave: gentle complex carry-in key injection (32 -> D complex)
    # Small scale (~2.5% of wave RMS at init) so entry prism & algebra turbine stay unchoked
    c_scale = 0.20 / math.sqrt(dim)
    self.carry_in_re = (Tensor.randn(CARRY_STATES, dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.carry_in_im = (Tensor.randn(CARRY_STATES, dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.carry_in_re.requires_grad = True
    self.carry_in_im.requires_grad = True

    # 3. Joint message-passing transition from [z_norm.re, z_norm.im, carry_msg_prev]
    in_w = 2 * dim + key_dim
    s1 = 1.0 / math.sqrt(in_w)
    s2 = 1.0 / math.sqrt(hidden_dim)
    self.dec_w1 = (Tensor.randn(in_w, hidden_dim, dtype=dtypes.float32) * s1).contiguous()
    self.dec_b1 = Tensor.zeros(hidden_dim, dtype=dtypes.float32, requires_grad=True)
    self.dec_w1.requires_grad = True

    # Next-breath discrete carry packet logits (32 keys) + learned sharpness compression dial
    self.carry_w = (Tensor.randn(hidden_dim, CARRY_STATES, dtype=dtypes.float32) * s2).contiguous()
    self.carry_b = Tensor.zeros(CARRY_STATES, dtype=dtypes.float32, requires_grad=True)
    self.carry_w.requires_grad = True
    self.log_sharp = Tensor.full((1,), math.log(max(init_sharpness, 0.5)), dtype=dtypes.float32, requires_grad=True)

    # Direct logit-space digit residual readout (O(1) gradient from Step 1, zero uniform convolution)
    self.digit_w = (Tensor.randn(hidden_dim, 10, dtype=dtypes.float32) * s2).contiguous()
    self.digit_b = Tensor.zeros(10, dtype=dtypes.float32, requires_grad=True)
    self.digit_w.requires_grad = True

    # 4. Learned logit-residual valve g_alu in [0, 1] from [op_embed, z_norm, carry_msg_prev]
    # Initialized clearly negative (default -3.5 -> ~2.9%) so wave core spools up unchoked
    g_in = op_dim + 2 * dim + key_dim
    self.gate_w = (Tensor.randn(g_in, 1, dtype=dtypes.float32) * (0.5 / math.sqrt(g_in))).contiguous()
    self.gate_b = Tensor.full((1,), self.gate_bias_init, dtype=dtypes.float32, requires_grad=True)
    self.gate_w.requires_grad = True

  def no_decay_params(self) -> List[Tensor]:
    return [self.dec_b1, self.carry_b, self.digit_b, self.gate_b, self.log_sharp]

  def sharpness(self) -> Tensor:
    """Positive inverse-temperature compression dial bounded in [0.5, 8.2]."""
    return self.log_sharp.clip(-0.7, 2.1).exp()

  def init_register(self, batch_size: int) -> Tensor:
    """Exact one-hot zero carry register r_0 = e_0 of shape (B, 32)."""
    return _get_init_carry(self.dec_w1.device).expand(batch_size, CARRY_STATES)

  def embed_carry(self, r_k: Tensor) -> ComplexTensor:
    """Project discrete carry key distribution r_k (B, 32) into complex wave injection (B, D)."""
    return ComplexTensor(r_k @ self.carry_in_re, r_k @ self.carry_in_im)

  def step(
    self,
    z: ComplexTensor,
    op_embed: Tensor,
    r_k: Tensor,
  ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Execute one breath of keyed carry message passing at Beat 4.

    Args:
      z:        Beat-4 complex wave state (B, D)
      op_embed: Operator embedding from SpectralEntryPrism (B, op_dim)
      r_k:      Incoming discrete carry packet (B, 32)

    Returns:
      (carry_digit_logits (B, 10), r_next (B, 32), g_alu (B, 1), carry_logits (B, 32))
    """
    z_feat = _rms_norm_complex_feat(z)            # (B, 2D)
    carry_msg = r_k @ self.carry_keys             # (B, key_dim)
    joint = Tensor.cat(z_feat, carry_msg, dim=-1) # (B, 2D + key_dim)
    h = (joint @ self.dec_w1 + self.dec_b1).silu()

    carry_logits = h @ self.carry_w + self.carry_b                 # (B, 32)
    r_next = (carry_logits * self.sharpness()).softmax(axis=-1)    # (B, 32)
    carry_digit_logits = h @ self.digit_w + self.digit_b           # (B, 10)

    g_in = Tensor.cat(op_embed, z_feat, carry_msg, dim=-1)
    g_alu = (g_in @ self.gate_w + self.gate_b).sigmoid()           # (B, 1)
    return carry_digit_logits, r_next, g_alu, carry_logits

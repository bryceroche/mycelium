"""Bottom-Up 2-Level Concept / Transformation Tree with 5-Harmonic Phase Binding (Run 12).

Eliminates ALL cross-join MLPs from the carry/arithmetic path (zero digit MLP, zero carry MLP):

  Level 0 — Shared Weight-Tied Leaf Concept x Transformation Binding (pure complex wave product):
    Operates identically on all 3 relative column digit pairs from x_rel[:, k, :]:
      Leaf 0: (a[k],   b[0])
      Leaf 1: (a[k-1], b[1])
      Leaf 2: (a[k-2], b[2])
    Each pair (u, v) embeds u -> Concept wave c_u in C^16, v -> Transformation wave t_v in C^16,
    binds them via complex multiplication (lw = c_u * t_v), and linearly decodes:
      - psi^{(j)}_m in C (m = 1..5): 5-harmonic Z_10 phase concept (unit-disk normalized)
      - v^{(j)} in R: scalar wave intensity (learned purely from data, zero hardcoded mul table)

  Level 1 — Binary Concept Tree (Associative Phase Binding & Intensity Superposition):
    Node 01:  psi^{(01)}_m = psi^{(0)}_m * psi^{(1)}_m       |  s_{01} = v^{(0)} + v^{(1)}
    Root:     psi^{root}_m = psi^{(01)}_m * psi^{(2)}_m      |  s_tree = s_{01} + v^{(2)} + E[r_k]/10

  Level 2 — Root Concept x Carry Transformation Binding + Conjugate Unbinding & Carry Quantization:
    - Phase Binding:        phi_m = psi^{root}_m * T_m(r_k)   (rotates all 5 Z_10 clocks by carry_in)
    - Conjugate Unbinding:  tree_digit_logits(d) = sum_m w_m * Re(phi_m * conj(exp(i*2*pi*m*d/10)))
    - Carry Quantization:   carry_logits[c] = -gamma * (s_tree - (c + 0.45))^2  for c in {0..31}
                            (exact mathematical partition of [0, 319] into integer quotients // 10)
    - Next Carry Register:  r_{k+1} = softmax(carry_logits)

  Local-Resonance Valve (Goldilocks valve from Run 10/11):
    Bias-free 2-layer operator resonance on op_embed + detached local modulation + fixed closed floor (-3.5).
    Routes digit_logits = (1 - g_alu) * wave_digit_logits + g_alu * tree_digit_logits so:
      - Non-mul tasks keep g_alu ~ 0.001 (99.9% pure 24-beat Wave core, unchoked!)
      - Multiplication routes cleanly to the 2-Level Tree (generalizing zero-shot to unseen 3x2 / 3x3!).
"""
from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np
from tinygrad import Tensor, Device, dtypes
from mycelium.wave.complex_tensor import ComplexTensor

CARRY_STATES = 32   # Discrete carry keys 0..31 (covers max 3x3 mul carry = 26 < 32)
KEY_DIM = 32        # Compressed carry key message width (for local valve & Digital->Wave)
LEAF_DIM = 16       # Complex wave width of shared Concept x Transformation leaf binding (> rank 9)
N_HARMONICS = 5     # Exact Z_10 Fourier harmonics m = 1, 2, 3, 4, 5 (10 = 2 x 5)

_Z10_TREE_CACHE: dict = {}


def _get_z10_tree_tables(device: str) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Return pre-realized Z_10 clock, e_0, tenths, and carry-bin tables on `device` (outside get_parameters)."""
  if device not in _Z10_TREE_CACHE:
    init_carry = np.zeros((1, CARRY_STATES), dtype=np.float32)
    init_carry[0, 0] = 1.0

    # Carry transformation phasors: C_COS[c, m-1] = cos(2*pi*m*(c % 10)/10), shape (32, 5)
    c_cos = np.zeros((CARRY_STATES, N_HARMONICS), dtype=np.float32)
    c_sin = np.zeros((CARRY_STATES, N_HARMONICS), dtype=np.float32)
    for c in range(CARRY_STATES):
      c10 = c % 10
      for m in range(1, N_HARMONICS + 1):
        ang = 2.0 * math.pi * m * c10 / 10.0
        c_cos[c, m - 1] = math.cos(ang)
        c_sin[c, m - 1] = math.sin(ang)

    # Conjugate unbinding clock basis: D_COS[m-1, d] = cos(2*pi*m*d/10), shape (5, 10)
    d_cos = np.zeros((N_HARMONICS, 10), dtype=np.float32)
    d_sin = np.zeros((N_HARMONICS, 10), dtype=np.float32)
    for m in range(1, N_HARMONICS + 1):
      for d in range(10):
        ang = 2.0 * math.pi * m * d / 10.0
        d_cos[m - 1, d] = math.cos(ang)
        d_sin[m - 1, d] = math.sin(ang)

    # Exact base-10 carry-in tenths [0.0, 0.1, ..., 3.1] (32, 1) and bin centers [0.45, 1.45, ..., 31.45] (1, 32)
    c_tenths = (np.arange(CARRY_STATES, dtype=np.float32) / 10.0).reshape(CARRY_STATES, 1)
    bin_centers = (np.arange(CARRY_STATES, dtype=np.float32) + 0.45).reshape(1, CARRY_STATES)

    _Z10_TREE_CACHE[device] = (
      Tensor(init_carry, device=device, requires_grad=False).realize(),
      Tensor(c_cos, device=device, requires_grad=False).realize(),
      Tensor(c_sin, device=device, requires_grad=False).realize(),
      Tensor(d_cos, device=device, requires_grad=False).realize(),
      Tensor(d_sin, device=device, requires_grad=False).realize(),
      Tensor(c_tenths, device=device, requires_grad=False).realize(),
      Tensor(bin_centers, device=device, requires_grad=False).realize(),
    )
  return _Z10_TREE_CACHE[device]


def _rms_norm_complex_feat(z: ComplexTensor, eps: float = 1e-6) -> Tensor:
  """Return AGC-decoupled normalized [z.re, z.im] of shape (B, 2D)."""
  rms = (z.abs2().mean(axis=-1, keepdim=True) + eps).sqrt()
  return Tensor.cat(z.re / rms, z.im / rms, dim=-1)


class DiscreteCarryALU:
  """Bottom-Up 2-Level Concept/Transformation Tree + 5-Harmonic Z_10 Phase Binding (zero MLPs)."""

  def __init__(
    self,
    dim: int,
    op_dim: int,
    hidden_dim: int = 64,
    key_dim: int = KEY_DIM,
    leaf_dim: int = LEAF_DIM,
    gate_bias_init: float = -3.5,
    init_bin_gamma: float = 0.5,
  ):
    self.dim = dim
    self.op_dim = op_dim
    self.hidden_dim = hidden_dim
    self.key_dim = key_dim
    self.leaf_dim = leaf_dim
    self.gate_bias_init = float(gate_bias_init)

    # Pre-warm Z_10 clock, tenths, and bin-center constants on active device (outside self.__dict__)
    _get_z10_tree_tables(Device.DEFAULT)

    # 1. Compressed carry key codebook (for valve local context) + Digital -> Wave injection
    self.carry_keys = (Tensor.randn(CARRY_STATES, key_dim, dtype=dtypes.float32) * 0.7).contiguous()
    self.carry_keys.requires_grad = True

    c_scale = 0.20 / math.sqrt(dim)
    self.carry_in_re = (Tensor.randn(CARRY_STATES, dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.carry_in_im = (Tensor.randn(CARRY_STATES, dim, dtype=dtypes.float32) * c_scale).contiguous()
    self.carry_in_re.requires_grad = True
    self.carry_in_im.requires_grad = True

    # 2. Level-0 Shared Weight-Tied Leaf Concept x Transformation Complex Binding (ZERO MLP!)
    # Embeds u -> c_u in C^{leaf_dim}, v -> t_v in C^{leaf_dim}, binds lw = c_u * t_v
    ls = 0.6 / math.sqrt(leaf_dim)
    self.leaf_u_re = (Tensor.randn(10, leaf_dim, dtype=dtypes.float32) * ls).contiguous()
    self.leaf_u_im = (Tensor.randn(10, leaf_dim, dtype=dtypes.float32) * ls).contiguous()
    self.leaf_v_re = (Tensor.randn(10, leaf_dim, dtype=dtypes.float32) * ls).contiguous()
    self.leaf_v_im = (Tensor.randn(10, leaf_dim, dtype=dtypes.float32) * ls).contiguous()
    self.leaf_u_re.requires_grad = True
    self.leaf_u_im.requires_grad = True
    self.leaf_v_re.requires_grad = True
    self.leaf_v_im.requires_grad = True

    # Pure linear readout from bound leaf wave [lw.re, lw.im] (2*leaf_dim) -> 5-harmonic phase + intensity
    lw_w = 2 * leaf_dim
    ps = 1.0 / math.sqrt(lw_w)
    self.leaf_psi_re_w = (Tensor.randn(lw_w, N_HARMONICS, dtype=dtypes.float32) * ps).contiguous()
    self.leaf_psi_im_w = (Tensor.randn(lw_w, N_HARMONICS, dtype=dtypes.float32) * ps).contiguous()
    # Initialize leaf phase bias near identity (1 + 0i) so associative 3-leaf product starts well-conditioned!
    self.leaf_psi_re_b = Tensor.full((N_HARMONICS,), 0.8, dtype=dtypes.float32, requires_grad=True)
    self.leaf_psi_im_b = Tensor.zeros(N_HARMONICS, dtype=dtypes.float32, requires_grad=True)
    self.leaf_psi_re_w.requires_grad = True
    self.leaf_psi_im_w.requires_grad = True

    self.leaf_mag_w = (Tensor.randn(lw_w, 1, dtype=dtypes.float32) * ps).contiguous()
    self.leaf_mag_b = Tensor.zeros(1, dtype=dtypes.float32, requires_grad=True)
    self.leaf_mag_w.requires_grad = True

    # Learned RBF sharpness gamma for base-10 carry-bin quantization (bounded in [0.25, 16.4])
    self.log_bin_gamma = Tensor.full((1,), math.log(max(init_bin_gamma, 0.25)), dtype=dtypes.float32, requires_grad=True)

    # Learned Parseval harmonic gains (bounded [0.5, 2.5], initialized in 2:2:2:2:1 Z_10 ratio)
    self.harm_gain = Tensor(np.array([1.5, 1.5, 1.5, 1.5, 0.75], dtype=np.float32), requires_grad=True)

    # 3. Goldilocks Local-Resonance Valve g_alu in [0, 1] (bias-free op_embed resonance + fixed closed floor)
    self.gate_op_w1 = (Tensor.randn(op_dim, 16, dtype=dtypes.float32) * (1.0 / math.sqrt(op_dim))).contiguous()
    self.gate_op_w2 = (Tensor.randn(16, 1, dtype=dtypes.float32) * (0.5 / math.sqrt(16))).contiguous()
    loc_in = 2 * dim + key_dim
    self.gate_loc_w = (Tensor.randn(loc_in, 1, dtype=dtypes.float32) * (0.25 / math.sqrt(loc_in))).contiguous()
    self.gate_op_w1.requires_grad = True
    self.gate_op_w2.requires_grad = True
    self.gate_loc_w.requires_grad = True

  def no_decay_params(self) -> List[Tensor]:
    return [
      self.leaf_psi_re_b,
      self.leaf_psi_im_b,
      self.leaf_mag_b,
      self.log_bin_gamma,
      self.harm_gain,
    ]

  def sharpness(self) -> Tensor:
    """Learned carry-bin RBF quantization sharpness gamma in [0.25, 16.4]."""
    return self.log_bin_gamma.clip(-1.4, 2.8).exp()

  def init_register(self, batch_size: int) -> Tensor:
    """Exact one-hot zero carry register r_0 = e_0 of shape (B, 32)."""
    init_carry, _, _, _, _, _, _ = _get_z10_tree_tables(self.leaf_u_re.device)
    return init_carry.expand(batch_size, CARRY_STATES)

  def embed_carry(self, r_k: Tensor) -> ComplexTensor:
    """Project discrete carry key distribution r_k (B, 32) into complex wave injection (B, D)."""
    return ComplexTensor(r_k @ self.carry_in_re, r_k @ self.carry_in_im)

  def _eval_leaves(self, xk: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Evaluate all 3 weight-tied Concept x Transformation leaves in ONE batched pass.

    Args:
      xk: Relative breath-k slice (B, 80) containing [a[k], a[k-1], a[k-2], b[0], b[1], b[2], c[k], m[k]].

    Returns:
      (psi_re (3, B, 5), psi_im (3, B, 5), v_mag (3, B))
    """
    bsz = xk.shape[0]
    u_all = Tensor.cat(xk[:, 0:10], xk[:, 10:20], xk[:, 20:30], dim=0)  # (3B, 10)
    v_all = Tensor.cat(xk[:, 30:40], xk[:, 40:50], xk[:, 50:60], dim=0) # (3B, 10)

    cu_re = u_all @ self.leaf_u_re
    cu_im = u_all @ self.leaf_u_im
    tv_re = v_all @ self.leaf_v_re
    tv_im = v_all @ self.leaf_v_im

    # Pure complex wave binding lw = c_u * t_v (Concept x Transformation)
    lw_re = cu_re * tv_re - cu_im * tv_im
    lw_im = cu_re * tv_im + cu_im * tv_re
    lw_feat = Tensor.cat(lw_re, lw_im, dim=-1)  # (3B, 2*leaf_dim)

    psi_re_raw = lw_feat @ self.leaf_psi_re_w + self.leaf_psi_re_b
    psi_im_raw = lw_feat @ self.leaf_psi_im_w + self.leaf_psi_im_b
    mag = (psi_re_raw.square() + psi_im_raw.square() + 0.16).sqrt()
    psi_re = (psi_re_raw / mag).reshape(3, bsz, N_HARMONICS)
    psi_im = (psi_im_raw / mag).reshape(3, bsz, N_HARMONICS)
    v_mag = (lw_feat @ self.leaf_mag_w + self.leaf_mag_b).reshape(3, bsz)
    return psi_re, psi_im, v_mag

  def step(
    self,
    z: ComplexTensor,
    xk: Tensor,
    op_embed: Tensor,
    r_k: Tensor,
  ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Execute one breath of the Bottom-Up 2-Level Concept/Transformation Tree.

    Returns:
      (tree_digit_logits (B, 10), r_next (B, 32), g_alu (B, 1), carry_logits (B, 32))
    """
    _, c_cos, c_sin, d_cos, d_sin, c_tenths, bin_centers = _get_z10_tree_tables(xk.device)

    # Level 0: Shared weight-tied Leaf Concept x Transformation binding
    psi_re, psi_im, v_mag = self._eval_leaves(xk)
    p0_re, p1_re, p2_re = psi_re[0], psi_re[1], psi_re[2]
    p0_im, p1_im, p2_im = psi_im[0], psi_im[1], psi_im[2]

    # Level 1: Binary Concept Tree — associative complex multiplication (p0 * p1) * p2
    n01_re = p0_re * p1_re - p0_im * p1_im
    n01_im = p0_re * p1_im + p0_im * p1_re
    root_re = n01_re * p2_re - n01_im * p2_im
    root_im = n01_re * p2_im + n01_im * p2_re

    # Level 2a: Root Concept x Carry Transformation binding + Conjugate Unbinding on Z_10 clock
    t_re = r_k @ c_cos  # (B, 5)
    t_im = r_k @ c_sin  # (B, 5)
    phi_re = root_re * t_re - root_im * t_im
    phi_im = root_re * t_im + root_im * t_re
    w_h = self.harm_gain.clip(0.5, 2.5)
    tree_digit_logits = (phi_re * w_h) @ d_cos + (phi_im * w_h) @ d_sin  # (B, 10)

    # Level 2b: Associative intensity superposition (v0 + v1) + v2 + E[r_k]/10 -> base-10 carry bins
    c_in_tens = (r_k @ c_tenths).squeeze(-1)                              # (B,)
    s_tree = (v_mag[0] + v_mag[1]) + v_mag[2] + c_in_tens                 # (B,)
    gamma = self.sharpness()
    carry_logits = -gamma * (s_tree.unsqueeze(-1) - bin_centers).square() # (B, 32)
    r_next = carry_logits.softmax(axis=-1)                                # (B, 32)

    # Local-Resonance Valve g_alu in [0, 1] (detached local context so valve sparsity never perturbs z)
    z_feat = _rms_norm_complex_feat(z)
    carry_msg = r_k @ self.carry_keys
    op_res = (op_embed @ self.gate_op_w1).silu() @ self.gate_op_w2
    loc_res = Tensor.cat(z_feat.detach(), carry_msg.detach(), dim=-1) @ self.gate_loc_w
    g_alu = (op_res + loc_res + self.gate_bias_init).sigmoid()
    return tree_digit_logits, r_next, g_alu, carry_logits

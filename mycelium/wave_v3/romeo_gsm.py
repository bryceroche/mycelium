"""Wave V3 Step 3 GSM8K Pointer Readers (S3-Ctrl, S3-A RomeoGSM, S3-Arch RomeoConvGSM) & Non-Oracle Panel A.

Implements docs/V3_STEP3_PREREG.md in pure tinygrad on AMD R9700 (DEV=PCI+AMD, JIT=2, ZERO Tensor.gather):
  - GSM8KPointerReader(mode="ctrl" | "wave" | "conv_wave", in_mode="stu" | "scratch"):
      * "ctrl"      (S3-Ctrl): Plain regularized Pre-Norm Transformer + causal step decoder (ZERO Wave V3 organs).
      * "wave"      (S3-A):    Identical backbone + Disjoint Role ⊕ Clock complex pointer planes (Step 2 E1b
                               zero-collision geometry) + Juliet alternating execution certificates & consumed marks.
      * "conv_wave" (S3-Arch): Multi-scale depthwise-separable Conv1D (k=3,5) + Attention hybrid encoder + Wave
                               V3 Disjoint Role ⊕ Clock decoder (architectural diversity member for Panel A).
  - Reuses the existing ledger's valid-set marginalized pointer loss (-log sum_{u in valid} p(u)).
  - Strictly non-oracle decode_programs_nonoracle() and score_panel_a_nonoracle(): NEVER accept gold_prog or gold_final.
"""
from __future__ import annotations
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave.exit_gate import compute_aurc, compute_ece
from mycelium.wave_v3.gsm8k_mining import (
  CONSTS,
  ID_TO_OP,
  KMAX,
  N_CONSTS,
  OP_TO_ID,
  JulietSymbolicExecutor,
  build_valid_pointer_mask,
  decode_unified_ptr,
  near,
  pick_first_valid,
)
from mycelium.wave_v3.romeo_juliet import LayerNorm1D, PreNormEncoderBlock, _init_linear

SEQ_PAD = 180  # Max token length across all 16,178 GSM8K items is 179 (zero truncation!)
PTR_DIM = SEQ_PAD + KMAX + N_CONSTS  # 180 + 10 + 29 = 219
N_OPS = 5  # +, -, *, /, . (STOP)
SCRATCH_VOCAB_SIZE = 1024  # Top-1024 tokens for zero-gather scratch diagnostic mode

_GSM_CONST_CACHE: Dict[Tuple[str, int, str], Tensor] = {}


def _get_const(name: str, arr: np.ndarray, device: str, dtype=dtypes.float32) -> Tensor:
  key = (name, int(arr.size), device)
  if key not in _GSM_CONST_CACHE:
    _GSM_CONST_CACHE[key] = Tensor(arr, device=device, dtype=dtype, requires_grad=False).realize()
  return _GSM_CONST_CACHE[key]


def _build_clock_frequencies(n_planes: int) -> np.ndarray:
  """Geometric multi-scale frequencies for Disjoint Clock subspace (relative tick rotation)."""
  # Spans period ~3 ticks to ~64 ticks cleanly without aliasing across sentences + 10 steps
  exps = np.linspace(0.0, 1.0, n_planes, dtype=np.float32)
  return (2.0 * math.pi) / (3.0 * (24.0 ** exps))


def _rotate_complex_pairs(x: Tensor, cos_t: Tensor, sin_t: Tensor) -> Tensor:
  """Rotate pairs (x_re, x_im) in last dim of shape (..., 2*P) by (cos_t, sin_t) of shape (..., P)."""
  p = cos_t.shape[-1]
  x_re = x[..., :p]
  x_im = x[..., p : 2 * p]
  y_re = x_re * cos_t - x_im * sin_t
  y_im = x_re * sin_t + x_im * cos_t
  return y_re.cat(y_im, dim=-1)


class ConvHybridEncoderBlock:
  """Multi-scale 1D Depthwise-Separable Conv (k=3, k=5) + Gated FFN block for S3-Arch (RomeoConvGSM)."""

  def __init__(self, d_model: int = 128, d_ff: int = 256, dropout: float = 0.2):
    self.d_model = d_model
    self.dropout = dropout
    self.ln1 = LayerNorm1D(d_model)
    # Depthwise conv weights (k=3 and k=5) implemented cleanly via shifted slices (zero gather, fast on gfx1201)
    self.dw3 = Tensor.normal(3, d_model, mean=0.0, std=1.0 / math.sqrt(3.0), dtype=dtypes.float32)
    self.dw5 = Tensor.normal(5, d_model, mean=0.0, std=1.0 / math.sqrt(5.0), dtype=dtypes.float32)
    self.pw_gate = _init_linear(2 * d_model, 2 * d_model)
    self.pw_out = _init_linear(d_model, d_model, scale=1.0 / math.sqrt(2.0 * d_model))

    self.ln2 = LayerNorm1D(d_model)
    self.ff1_w = _init_linear(d_model, d_ff)
    self.ff1_b = Tensor.zeros(d_ff, dtype=dtypes.float32)
    self.ff2_w = _init_linear(d_ff, d_model, scale=1.0 / math.sqrt(2.0 * d_ff))
    self.ff2_b = Tensor.zeros(d_model, dtype=dtypes.float32)

  def _dw_conv(self, h: Tensor, w: Tensor, k: int) -> Tensor:
    # h: (B, L, D), w: (k, D)
    b, l, d = h.shape
    pad = k // 2
    z = Tensor.zeros(b, pad, d, device=h.device, dtype=dtypes.float32)
    hp = z.cat(h, z, dim=1)  # (B, L + 2*pad, D)
    acc = hp[:, 0:l, :] * w[0].reshape(1, 1, d)
    for j in range(1, k):
      acc = acc + hp[:, j : j + l, :] * w[j].reshape(1, 1, d)
    return acc

  def __call__(self, x: Tensor, key_pad_mask: Tensor) -> Tensor:
    valid = (1.0 - key_pad_mask).unsqueeze(-1)
    h = self.ln1(x) * valid
    c3 = self._dw_conv(h, self.dw3, 3)
    c5 = self._dw_conv(h, self.dw5, 5)
    g_in = c3.cat(c5, dim=-1) @ self.pw_gate
    val_p, gate_p = g_in[:, :, : self.d_model], g_in[:, :, self.d_model :].sigmoid()
    ctx = (val_p * gate_p) @ self.pw_out
    if self.dropout > 0.0:
      ctx = ctx.dropout(self.dropout)
    x = x + ctx * valid

    ff = (self.ln2(x) @ self.ff1_w + self.ff1_b).gelu()
    if self.dropout > 0.0:
      ff = ff.dropout(self.dropout)
    ff = ff @ self.ff2_w + self.ff2_b
    if self.dropout > 0.0:
      ff = ff.dropout(self.dropout)
    return x + ff * valid


class CausalStepDecoderBlock:
  """Pre-Norm Causal Step Self-Attention + Cross-Attention to Question Memory + GELU FFN."""

  def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, dropout: float = 0.2):
    assert d_model % n_heads == 0
    self.d_model = d_model
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads
    self.dropout = dropout
    self.scale = 1.0 / math.sqrt(self.head_dim)

    # Causal self-attention over KMAX steps
    self.ln_sa = LayerNorm1D(d_model)
    self.sa_qkv = _init_linear(d_model, 3 * d_model)
    self.sa_out = _init_linear(d_model, d_model, scale=1.0 / math.sqrt(2.0 * d_model))

    # Cross-attention from steps to question tokens
    self.ln_xq = LayerNorm1D(d_model)
    self.ln_xkv = LayerNorm1D(d_model)
    self.x_q = _init_linear(d_model, d_model)
    self.x_kv = _init_linear(d_model, 2 * d_model)
    self.x_out = _init_linear(d_model, d_model, scale=1.0 / math.sqrt(2.0 * d_model))

    # FFN
    self.ln_ff = LayerNorm1D(d_model)
    self.ff1_w = _init_linear(d_model, d_ff)
    self.ff1_b = Tensor.zeros(d_ff, dtype=dtypes.float32)
    self.ff2_w = _init_linear(d_ff, d_model, scale=1.0 / math.sqrt(2.0 * d_ff))
    self.ff2_b = Tensor.zeros(d_model, dtype=dtypes.float32)

  def __call__(self, s: Tensor, mem: Tensor, mem_pad_mask: Tensor, causal_mask: Tensor) -> Tensor:
    # s: (B, K, D), mem: (B, L, D), mem_pad_mask: (B, L), causal_mask: (1, 1, K, K) with 0 / -1e9
    b, k, d = s.shape
    l = mem.shape[1]

    # 1. Causal step self-attention
    h = self.ln_sa(s)
    qkv = (h @ self.sa_qkv).reshape(b, k, 3, self.n_heads, self.head_dim)
    q = qkv[:, :, 0].transpose(1, 2)
    kk = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    att = (q @ kk.transpose(-1, -2)) * self.scale + causal_mask
    w = att.softmax(axis=-1)
    if self.dropout > 0.0:
      w = w.dropout(self.dropout)
    ctx = (w @ v).transpose(1, 2).reshape(b, k, d) @ self.sa_out
    if self.dropout > 0.0:
      ctx = ctx.dropout(self.dropout)
    s = s + ctx

    # 2. Cross-attention into question memory
    qh = (self.ln_xq(s) @ self.x_q).reshape(b, k, self.n_heads, self.head_dim).transpose(1, 2)
    kv = (self.ln_xkv(mem) @ self.x_kv).reshape(b, l, 2, self.n_heads, self.head_dim)
    kh = kv[:, :, 0].transpose(1, 2)
    vh = kv[:, :, 1].transpose(1, 2)
    xatt = (qh @ kh.transpose(-1, -2)) * self.scale + mem_pad_mask.reshape(b, 1, 1, l) * (-1e9)
    xw = xatt.softmax(axis=-1)
    if self.dropout > 0.0:
      xw = xw.dropout(self.dropout)
    xctx = (xw @ vh).transpose(1, 2).reshape(b, k, d) @ self.x_out
    if self.dropout > 0.0:
      xctx = xctx.dropout(self.dropout)
    s = s + xctx

    # 3. FFN
    ff = (self.ln_ff(s) @ self.ff1_w + self.ff1_b).gelu()
    if self.dropout > 0.0:
      ff = ff.dropout(self.dropout)
    ff = ff @ self.ff2_w + self.ff2_b
    if self.dropout > 0.0:
      ff = ff.dropout(self.dropout)
    return s + ff


class GSM8KPointerReader:
  """Unified Wave V3 Step 3 GSM8K Pointer Reader supporting S3-Ctrl, S3-A (RomeoGSM), and S3-Arch (RomeoConvGSM)."""

  def __init__(
    self,
    mode: str = "wave",        # "ctrl" | "wave" | "conv_wave"
    in_mode: str = "stu",      # "stu" (2048-dim Llama-free student states) | "scratch" (top-1024 vocab)
    d_model: int = 128,
    n_heads: int = 4,
    d_ff: int = 256,
    n_enc: int = 3,
    n_dec: int = 2,
    dropout: float = 0.20,
    stu_dim: int = 2048,
  ):
    assert mode in ("ctrl", "wave", "conv_wave", "sil", "silp", "silt")
    assert in_mode in ("stu", "scratch")
    self.mode = mode
    self.in_mode = in_mode
    self.use_wave = mode in ("wave", "conv_wave")
    # Silhouette road (docs/V3_SILHOUETTE_PREREG.md): S3-Ctrl chassis + each step's committed op type rotates its pointer
    # queries by a learned per-type phase (phase binding as a network switch). "silp" = placebo: the type comes from another item.
    self.use_sil = mode in ("sil", "silp", "silt")
    # "silt" (Spark 1, the combination lock): inverse ops turn the dial backward -- phi(-) = -phi(+), phi(/) = -phi(*).
    self.d_model = d_model
    self.dropout = dropout
    self.clk_planes = d_model // 4  # 32 complex planes = 64 real dims (disjoint Clock half)
    self.role_planes = d_model // 4  # 32 complex planes = 64 real dims (disjoint Role half)

    # Input projection
    if in_mode == "stu":
      self.in_ln = LayerNorm1D(stu_dim)
      self.in_proj = _init_linear(stu_dim, d_model)
    else:
      self.tok_emb = Tensor.normal(SCRATCH_VOCAB_SIZE, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)

    # Structural token markers (numeral flag + name flag + sentence/token pos)
    self.num_flag_emb = Tensor.normal(2, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.name_flag_emb = Tensor.normal(2, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.pos_emb = Tensor.normal(SEQ_PAD, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)

    # Question encoder (3 blocks; S3-Arch swaps layer 0 for ConvHybridEncoderBlock)
    if mode == "conv_wave":
      self.enc_blocks = [ConvHybridEncoderBlock(d_model, d_ff, dropout=dropout)] + [
        PreNormEncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_enc - 1)
      ]
    else:
      self.enc_blocks = [PreNormEncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_enc)]
    self.enc_ln = LayerNorm1D(d_model)

    # Causal step decoder (KMAX = 10 breaths)
    self.step_pos_emb = Tensor.normal(KMAX, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.prev_op_emb = Tensor.normal(N_OPS + 1, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)  # 0..4 + BOS(5)
    self.dec_blocks = [CausalStepDecoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_dec)]
    self.dec_ln = LayerNorm1D(d_model)

    # Wave V3 Organ 2: Juliet execution certificates (valid, is_int, is_nonneg) + consumed-operand bias
    if self.use_wave:
      self.cert_proj = _init_linear(3, d_model)
      self.consumed_tok_bias = Tensor.zeros(1, dtype=dtypes.float32)
      self.consumed_step_bias = Tensor.zeros(1, dtype=dtypes.float32)
      # Wave V3 Organ 1: Disjoint Role phase angles for LHS & RHS (32 complex planes each, ZERO overlap with Clock!)
      self.role_phi_a = Tensor.normal(self.role_planes, mean=0.0, std=0.25, dtype=dtypes.float32)
      self.role_phi_b = Tensor.normal(self.role_planes, mean=0.0, std=0.25, dtype=dtypes.float32)

    # Op & Pointer readout heads (exact same parameter count in ctrl vs wave, except tiny role_phi/cert_proj < 0.1%)
    self.op_w = _init_linear(d_model, N_OPS)
    self.op_b = Tensor.zeros(N_OPS, dtype=dtypes.float32)

    self.qa_w = _init_linear(d_model, d_model)
    self.qb_w = _init_linear(d_model, d_model)
    self.kt_w = _init_linear(d_model, d_model)
    self.ks_w = _init_linear(d_model, d_model)
    self.const_keys = Tensor.normal(N_CONSTS, d_model, mean=0.0, std=0.05, dtype=dtypes.float32)
    self.ptr_scale = 1.0 / math.sqrt(float(d_model))
    if self.use_sil:
      # Mandatory road: per-type phases start spread over [-pi, pi], so the switch is ON from birth; no gain to vote down.
      n_free = 3 if mode == "silt" else N_OPS  # silt: free phases for (+, *, STOP) only
      self.sil_phi_a = Tensor.uniform(n_free, d_model // 2, low=-math.pi, high=math.pi, dtype=dtypes.float32)
      self.sil_phi_b = Tensor.uniform(n_free, d_model // 2, low=-math.pi, high=math.pi, dtype=dtypes.float32)

  def _sil_phases(self, phi: Tensor) -> Tensor:
    if self.mode != "silt": return phi
    # OP_TO_ID: + 0, - 1, * 2, / 3, . 4  ->  [phi+, -phi+, phi*, -phi*, phi_stop]
    return Tensor.stack(phi[0], -phi[0], phi[1], -phi[1], phi[2], dim=0)

  def param_count(self) -> int:
    return int(sum(int(np.prod(p.shape)) for p in get_parameters(self)))

  def _causal_mask(self, device: str) -> Tensor:
    m = np.triu(np.full((1, 1, KMAX, KMAX), -1e9, dtype=np.float32), k=1)
    return _get_const("causal_kmax", m, device)

  def _clock_freqs(self, device: str) -> Tensor:
    f = _build_clock_frequencies(self.clk_planes)
    return _get_const("clk_freqs", f, device)

  def _prev_step_mask(self, device: str) -> Tensor:
    # Step k may only point to strictly earlier steps j < k -> mask[k, j] = 0 if j < k else -1e9
    m = np.where(np.arange(KMAX)[:, None] > np.arange(KMAX)[None, :], 0.0, -1e9).astype(np.float32)
    return _get_const("prev_step_mask", m, device)

  def encode_question(
    self,
    x_in: Tensor,        # (B, L, 2048) float32 if stu, else (B, L) int32 if scratch
    is_num: Tensor,      # (B, L) float32 in {0, 1}
    is_name: Tensor,     # (B, L) float32 in {0, 1}
    pad_mask: Tensor,    # (B, L) float32 where 1.0 = PAD
  ) -> Tensor:
    b, l = pad_mask.shape
    if self.in_mode == "stu":
      x = self.in_ln(x_in) @ self.in_proj
    else:
      ar = _get_const("scratch_ar", np.arange(SCRATCH_VOCAB_SIZE, dtype=np.int32), x_in.device, dtype=dtypes.int32)
      oh = (x_in.unsqueeze(-1) == ar).cast(dtypes.float32)
      x = oh @ self.tok_emb

    # Zero-gather flag embeddings
    num_e = is_num.unsqueeze(-1) * self.num_flag_emb[1] + (1.0 - is_num).unsqueeze(-1) * self.num_flag_emb[0]
    nam_e = is_name.unsqueeze(-1) * self.name_flag_emb[1] + (1.0 - is_name).unsqueeze(-1) * self.name_flag_emb[0]
    x = x + num_e + nam_e + self.pos_emb[:l].unsqueeze(0)
    if self.dropout > 0.0:
      x = x.dropout(self.dropout)

    for blk in self.enc_blocks:
      x = blk(x, pad_mask)
    return self.enc_ln(x)

  def decode_steps_from_mem(
    self,
    mem: Tensor,            # (B, L, D)
    pad_mask: Tensor,       # (B, L)
    num_mask: Tensor,       # (B, L) float32: 1.0 where token has a numeric value (pointer-eligible)
    tok_ticks: Tensor,      # (B, L) float32: sentence id per token
    step_ticks: Tensor,     # (B, K) float32: max_sid + 1 + k
    prev_ops: Tensor,       # (B, K) int32: previous step op (5=BOS at k=0, 0..4 at k>0)
    prev_certs: Tensor,     # (B, K, 3) float32: Juliet certificates (valid, is_int, is_nonneg) for step k-1
    consumed_tok: Tensor,   # (B, K, L) float32: tokens consumed before step k
    consumed_step: Tensor,  # (B, K, K) float32: steps consumed before step k
    sil_type: Tensor | None = None,  # (B, K, N_OPS) one-hot override of the silhouette type (oracle read only)
  ) -> Tuple[Tensor, Tensor, Tensor]:
    """Return (op_logits (B, K, 5), ptr_a_logits (B, K, 219), ptr_b_logits (B, K, 219))."""
    b, l, d = mem.shape
    op_ar = _get_const("op_ar6", np.arange(N_OPS + 1, dtype=np.int32), prev_ops.device, dtype=dtypes.int32)
    prev_oh = (prev_ops.unsqueeze(-1) == op_ar).cast(dtypes.float32)  # (B, K, 6)
    s = self.step_pos_emb.unsqueeze(0).expand(b, KMAX, d) + (prev_oh @ self.prev_op_emb)
    if self.use_wave:
      s = s + (prev_certs @ self.cert_proj)

    cmask = self._causal_mask(mem.device)
    for blk in self.dec_blocks:
      s = blk(s, mem, pad_mask, cmask)
    s = self.dec_ln(s)  # (B, K, D)

    op_logits = s @ self.op_w + self.op_b  # (B, K, 5)

    qa = s @ self.qa_w  # (B, K, D)
    qb = s @ self.qb_w
    if self.use_sil:
      # The silhouette: this step's committed type (hard, detached: train == eval, no gradient from pointers into the op head).
      if sil_type is None:
        ar = _get_const("op_ar5s", np.arange(N_OPS, dtype=np.int32), mem.device, dtype=dtypes.int32)
        sil_type = (op_logits.detach().argmax(axis=-1).unsqueeze(-1) == ar).cast(dtypes.float32)  # (B, K, 5)
        if self.mode == "silp": sil_type = sil_type[1:].cat(sil_type[:1], dim=0)  # placebo: another item's types
      ang_a, ang_b = sil_type @ self._sil_phases(self.sil_phi_a), sil_type @ self._sil_phases(self.sil_phi_b)  # (B, K, D/2)
      qa = _rotate_complex_pairs(qa, ang_a.cos(), ang_a.sin())
      qb = _rotate_complex_pairs(qb, ang_b.cos(), ang_b.sin())
    kt = mem @ self.kt_w  # (B, L, D)
    ks = s @ self.ks_w    # (B, K, D)
    kc = self.const_keys.unsqueeze(0).expand(b, N_CONSTS, d)  # (B, 29, D)

    if self.use_wave:
      # Disjoint Role ⊕ Clock pointer space:
      #   [0 : D/2]  = Clock subspace (32 complex planes rotated by sentence/step tick)
      #   [D/2 : D]  = Role subspace  (32 complex planes rotated by learned LHS/RHS role phase — ZERO overlap!)
      half = d // 2
      freqs = self._clock_freqs(mem.device).reshape(1, 1, self.clk_planes)

      # Clock angles
      t_ang = tok_ticks.unsqueeze(-1) * freqs   # (B, L, 32)
      s_ang = step_ticks.unsqueeze(-1) * freqs  # (B, K, 32)
      t_cos, t_sin = t_ang.cos(), t_ang.sin()
      s_cos, s_sin = s_ang.cos(), s_ang.sin()

      # Role phase angles (strictly in [half : d])
      ra_cos, ra_sin = self.role_phi_a.cos().reshape(1, 1, self.role_planes), self.role_phi_a.sin().reshape(1, 1, self.role_planes)
      rb_cos, rb_sin = self.role_phi_b.cos().reshape(1, 1, self.role_planes), self.role_phi_b.sin().reshape(1, 1, self.role_planes)

      qa = _rotate_complex_pairs(qa[:, :, :half], s_cos, s_sin).cat(_rotate_complex_pairs(qa[:, :, half:], ra_cos, ra_sin), dim=-1)
      qb = _rotate_complex_pairs(qb[:, :, :half], s_cos, s_sin).cat(_rotate_complex_pairs(qb[:, :, half:], rb_cos, rb_sin), dim=-1)
      kt = _rotate_complex_pairs(kt[:, :, :half], t_cos, t_sin).cat(kt[:, :, half:], dim=-1)
      ks = _rotate_complex_pairs(ks[:, :, :half], s_cos, s_sin).cat(ks[:, :, half:], dim=-1)

    # Unified pointer logits over [text (L=180); prior_steps (K=10); consts (29)]
    tok_mask_bias = (1.0 - num_mask).reshape(b, 1, l) * (-1e9)
    step_mask_bias = self._prev_step_mask(mem.device).reshape(1, KMAX, KMAX)

    la_t = (qa @ kt.transpose(-1, -2)) * self.ptr_scale + tok_mask_bias
    la_s = (qa @ ks.transpose(-1, -2)) * self.ptr_scale + step_mask_bias
    la_c = (qa @ kc.transpose(-1, -2)) * self.ptr_scale

    lb_t = (qb @ kt.transpose(-1, -2)) * self.ptr_scale + tok_mask_bias
    lb_s = (qb @ ks.transpose(-1, -2)) * self.ptr_scale + step_mask_bias
    lb_c = (qb @ kc.transpose(-1, -2)) * self.ptr_scale

    if self.use_wave:
      la_t = la_t + consumed_tok * self.consumed_tok_bias
      lb_t = lb_t + consumed_tok * self.consumed_tok_bias
      la_s = la_s + consumed_step * self.consumed_step_bias
      lb_s = lb_s + consumed_step * self.consumed_step_bias

    ptr_a = la_t.cat(la_s, la_c, dim=-1)  # (B, K, 219)
    ptr_b = lb_t.cat(lb_s, lb_c, dim=-1)  # (B, K, 219)
    return op_logits, ptr_a, ptr_b

  def compute_loss(
    self,
    x_in: Tensor,
    is_num: Tensor,
    is_name: Tensor,
    pad_mask: Tensor,
    num_mask: Tensor,
    tok_ticks: Tensor,
    step_ticks: Tensor,
    prev_ops: Tensor,
    prev_certs: Tensor,
    consumed_tok: Tensor,
    consumed_step: Tensor,
    gold_ops: Tensor,      # (B, K) int32 in 0..4
    op_mask: Tensor,       # (B, K) float32: 1.0 for active steps + the STOP step
    ptr_mask: Tensor,      # (B, K) float32: 1.0 for active binary steps only
    valid_a: Tensor,       # (B, K, 219) float32 multi-positive valid mask
    valid_b: Tensor,       # (B, K, 219) float32 multi-positive valid mask
    label_smooth: float = 0.05,
  ) -> Tensor:
    mem = self.encode_question(x_in, is_num, is_name, pad_mask)
    op_logits, ptr_a, ptr_b = self.decode_steps_from_mem(
      mem, pad_mask, num_mask, tok_ticks, step_ticks, prev_ops, prev_certs, consumed_tok, consumed_step
    )

    # 1. Operator CE with light label smoothing (zero gather)
    op_ar = _get_const("op_ar5", np.arange(N_OPS, dtype=np.int32), gold_ops.device, dtype=dtypes.int32)
    op_oh = (gold_ops.unsqueeze(-1) == op_ar).cast(dtypes.float32)
    op_tgt = op_oh * (1.0 - label_smooth) + (label_smooth / float(N_OPS))
    op_nll = -(op_tgt * op_logits.log_softmax(axis=-1)).sum(axis=-1)
    loss_op = (op_nll * op_mask).sum() / (op_mask.sum() + 1e-6)

    # 2. Marginalized valid-set pointer NLL: -log sum_{u in valid} p(u) (reused from gsm_trunk_reader.py:236)
    def _marg_nll(logits: Tensor, valid_m: Tensor) -> Tensor:
      log_p = logits.log_softmax(axis=-1)
      # logsumexp over valid indices: max + log(sum(valid * exp(log_p - max)))
      masked_lp = log_p * valid_m + (1.0 - valid_m) * (-1e4)
      m_max = masked_lp.max(axis=-1, keepdim=True)
      lse = m_max.squeeze(-1) + ((masked_lp - m_max).exp() * valid_m).sum(axis=-1).clip(1e-12, 1e12).log()
      return -lse

    nll_a = _marg_nll(ptr_a, valid_a)
    nll_b = _marg_nll(ptr_b, valid_b)
    loss_ptr = ((nll_a + nll_b) * ptr_mask).sum() / (ptr_mask.sum() + 1e-6)
    return loss_op + loss_ptr


def build_scratch_vocab(train_items: Sequence[Dict[str, object]], max_size: int = SCRATCH_VOCAB_SIZE) -> Dict[str, int]:
  """Build compact frequency vocabulary from TRAIN split only (0=<PAD>, 1=<UNK>, 2=<num>, ...)."""
  import collections
  cnt = collections.Counter(w for it in train_items for w in it["toks"])
  vocab = {"<PAD>": 0, "<UNK>": 1, "<num>": 2}
  for w, _ in cnt.most_common():
    if w not in vocab and len(vocab) < max_size:
      vocab[w] = len(vocab)
  return vocab


def prepare_batch_arrays(
  items: Sequence[Dict[str, object]],
  stu_states: np.ndarray | None,
  in_mode: str = "stu",
  scratch_vocab: Dict[str, int] | None = None,
  include_gold: bool = True,
) -> Dict[str, np.ndarray]:
  """Pack a list of GSM8K items into padded numpy batch tensors.

  When include_gold=False (ZERO-ORACLE EVALUATION PATH), ONLY raw question fields
  (toks, vals, isn, sid, st0) are ever touched!
  """
  b = len(items)
  if in_mode == "stu":
    assert stu_states is not None
    x_in = np.zeros((b, SEQ_PAD, stu_states.shape[1]), dtype=np.float32)
  else:
    assert scratch_vocab is not None
    x_in = np.zeros((b, SEQ_PAD), dtype=np.int32)

  is_num = np.zeros((b, SEQ_PAD), dtype=np.float32)
  is_name = np.zeros((b, SEQ_PAD), dtype=np.float32)
  pad_mask = np.ones((b, SEQ_PAD), dtype=np.float32)
  num_mask = np.zeros((b, SEQ_PAD), dtype=np.float32)
  tok_ticks = np.zeros((b, SEQ_PAD), dtype=np.float32)
  step_ticks = np.zeros((b, KMAX), dtype=np.float32)

  for bi, it in enumerate(items):
    toks = it["toks"]
    vals = it["vals"]
    isn = it["isn"]
    sid = it["sid"]
    l = min(len(toks), SEQ_PAD)
    pad_mask[bi, :l] = 0.0
    if in_mode == "stu":
      s0 = int(it["st0"])
      x_in[bi, :l] = stu_states[s0 : s0 + l].astype(np.float32)
    else:
      for ti in range(l):
        x_in[bi, ti] = scratch_vocab.get(toks[ti], 1)

    max_sid = 0
    for ti in range(l):
      if vals[ti] is not None:
        is_num[bi, ti] = 1.0
        num_mask[bi, ti] = 1.0
      if isn[ti]:
        is_name[bi, ti] = 1.0
      tok_ticks[bi, ti] = float(sid[ti])
      if sid[ti] > max_sid:
        max_sid = int(sid[ti])
    step_ticks[bi] = float(max_sid + 1) + np.arange(KMAX, dtype=np.float32)

  out = {
    "x_in": x_in,
    "is_num": is_num,
    "is_name": is_name,
    "pad_mask": pad_mask,
    "num_mask": num_mask,
    "tok_ticks": tok_ticks,
    "step_ticks": step_ticks,
  }
  if not include_gold:
    return out

  # Teacher-forced training targets (gold used strictly for training!)
  prev_ops = np.full((b, KMAX), 5, dtype=np.int32)  # 5 = BOS
  prev_certs = np.zeros((b, KMAX, 3), dtype=np.float32)
  consumed_tok = np.zeros((b, KMAX, SEQ_PAD), dtype=np.float32)
  consumed_step = np.zeros((b, KMAX, KMAX), dtype=np.float32)
  gold_ops = np.full((b, KMAX), OP_TO_ID["."], dtype=np.int32)
  op_mask = np.zeros((b, KMAX), dtype=np.float32)
  ptr_mask = np.zeros((b, KMAX), dtype=np.float32)
  valid_a = np.zeros((b, KMAX, PTR_DIM), dtype=np.float32)
  valid_b = np.zeros((b, KMAX, PTR_DIM), dtype=np.float32)

  for bi, it in enumerate(items):
    prog = it["prog"]
    vals = it["vals"]
    n_st = min(len(prog), KMAX)
    prior_out: List[float] = []
    ct = np.zeros((SEQ_PAD,), dtype=np.float32)
    cs = np.zeros((KMAX,), dtype=np.float32)

    for k in range(n_st):
      op, va, vb = prog[k]
      gold_ops[bi, k] = OP_TO_ID[op]
      op_mask[bi, k] = 1.0
      ptr_mask[bi, k] = 1.0
      valid_a[bi, k] = build_valid_pointer_mask(va, seq_len=SEQ_PAD, kmax=KMAX, n_consts=N_CONSTS)
      valid_b[bi, k] = build_valid_pointer_mask(vb, seq_len=SEQ_PAD, kmax=KMAX, n_consts=N_CONSTS)
      consumed_tok[bi, k] = ct
      consumed_step[bi, k] = cs

      pa, pb = pick_first_valid(va), pick_first_valid(vb)
      res_v, cert = JulietSymbolicExecutor.execute_step(op, pa, pb, vals, prior_out)
      prior_out.append(float(res_v) if res_v is not None else 0.0)
      if k + 1 < KMAX:
        prev_ops[bi, k + 1] = OP_TO_ID[op]
        prev_certs[bi, k + 1] = [1.0 if cert.valid else 0.0, 1.0 if cert.is_int else 0.0, 1.0 if cert.is_nonneg else 0.0]
      for kind, idx in (pa, pb):
        if kind == "t" and 0 <= idx < SEQ_PAD:
          ct[idx] = 1.0
        elif kind == "s" and 0 <= idx < KMAX:
          cs[idx] = 1.0

    # Mark STOP step if program shorter than KMAX
    if n_st < KMAX:
      gold_ops[bi, n_st] = OP_TO_ID["."]
      op_mask[bi, n_st] = 1.0
      consumed_tok[bi, n_st] = ct
      consumed_step[bi, n_st] = cs

  out.update({
    "prev_ops": prev_ops,
    "prev_certs": prev_certs,
    "consumed_tok": consumed_tok,
    "consumed_step": consumed_step,
    "gold_ops": gold_ops,
    "op_mask": op_mask,
    "ptr_mask": ptr_mask,
    "valid_a": valid_a,
    "valid_b": valid_b,
  })
  return out


def strip_gold_for_nonoracle_eval(items: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
  """ZERO-ORACLE AUDIT BOUNDARY: strips 'prog' and 'final' so decoder NEVER receives gold."""
  return [
    {k: it[k] for k in ("toks", "vals", "isn", "sid", "st0") if k in it}
    for it in items
  ]


def _np_softmax(x: np.ndarray) -> np.ndarray:
  m = x.max(axis=-1, keepdims=True)
  e = np.exp(x - m)
  return e / (e.sum(axis=-1, keepdims=True) + 1e-12)


def decode_programs_nonoracle(
  model: GSM8KPointerReader,
  raw_items: Sequence[Dict[str, object]],
  stu_states: np.ndarray | None,
  scratch_vocab: Dict[str, int] | None = None,
  batch_size: int = 64,
) -> List[Dict[str, object]]:
  """Sequentially decode GSM8K pointer programs with breath-by-breath Juliet alternation (ZERO gold access!).

  Asserts that no item in raw_items contains 'prog' or 'final' (Zero-Oracle Audit Guard).
  """
  for it in raw_items:
    assert "prog" not in it and "final" not in it, "ZERO-ORACLE VIOLATION: gold keys passed to decoder!"

  n = len(raw_items)
  decoded: List[Dict[str, object]] = []
  prev_training = Tensor.training
  Tensor.training = False
  try:
    for start in range(0, n, batch_size):
      batch_items = raw_items[start : start + batch_size]
      b = len(batch_items)
      arrs = prepare_batch_arrays(batch_items, stu_states, in_mode=model.in_mode, scratch_vocab=scratch_vocab, include_gold=False)

      x_t = Tensor(arrs["x_in"], dtype=dtypes.float32 if model.in_mode == "stu" else dtypes.int32)
      is_num_t = Tensor(arrs["is_num"], dtype=dtypes.float32)
      is_name_t = Tensor(arrs["is_name"], dtype=dtypes.float32)
      pad_t = Tensor(arrs["pad_mask"], dtype=dtypes.float32)
      num_t = Tensor(arrs["num_mask"], dtype=dtypes.float32)
      tt_t = Tensor(arrs["tok_ticks"], dtype=dtypes.float32)
      st_t = Tensor(arrs["step_ticks"], dtype=dtypes.float32)

      # Encode question ONCE per batch
      mem = model.encode_question(x_t, is_num_t, is_name_t, pad_t).realize()

      prev_ops = np.full((b, KMAX), 5, dtype=np.int32)
      prev_certs = np.zeros((b, KMAX, 3), dtype=np.float32)
      consumed_tok = np.zeros((b, KMAX, SEQ_PAD), dtype=np.float32)
      consumed_step = np.zeros((b, KMAX, KMAX), dtype=np.float32)

      progs: List[List[Tuple[str, Tuple[str, int], Tuple[str, int]]]] = [[] for _ in range(b)]
      prior_outs: List[List[float]] = [[] for _ in range(b)]
      step_confs: List[List[float]] = [[] for _ in range(b)]
      done = [False] * b
      all_valid = [True] * b
      ct = np.zeros((b, SEQ_PAD), dtype=np.float32)
      cs = np.zeros((b, KMAX), dtype=np.float32)

      for k in range(KMAX):
        if all(done):
          break
        consumed_tok[:, k] = ct
        consumed_step[:, k] = cs
        op_l, pa_l, pb_l = model.decode_steps_from_mem(
          mem,
          pad_t,
          num_t,
          tt_t,
          st_t,
          Tensor(prev_ops, dtype=dtypes.int32),
          Tensor(prev_certs, dtype=dtypes.float32),
          Tensor(consumed_tok, dtype=dtypes.float32),
          Tensor(consumed_step, dtype=dtypes.float32),
        )
        op_p = _np_softmax(op_l[:, k, :].numpy())
        pa_p = _np_softmax(pa_l[:, k, :].numpy())
        pb_p = _np_softmax(pb_l[:, k, :].numpy())

        for bi in range(b):
          if done[bi]:
            continue
          op_i = int(op_p[bi].argmax())
          op_c = float(op_p[bi, op_i])
          op_s = ID_TO_OP[op_i]
          if op_s == ".":
            step_confs[bi].append(op_c)
            done[bi] = True
            continue

          ia = int(pa_p[bi].argmax())
          ib = int(pb_p[bi].argmax())
          pa = decode_unified_ptr(ia, seq_len=SEQ_PAD, kmax=KMAX)
          pb = decode_unified_ptr(ib, seq_len=SEQ_PAD, kmax=KMAX)
          progs[bi].append((op_s, pa, pb))
          step_confs[bi].append(op_c * float(pa_p[bi, ia]) * float(pb_p[bi, ib]))

          val_k, cert = JulietSymbolicExecutor.execute_step(op_s, pa, pb, batch_items[bi]["vals"], prior_outs[bi])
          if cert.valid and val_k is not None:
            prior_outs[bi].append(float(val_k))
          else:
            all_valid[bi] = False
            prior_outs[bi].append(0.0)

          if k + 1 < KMAX:
            prev_ops[bi, k + 1] = op_i
            prev_certs[bi, k + 1] = [1.0 if cert.valid else 0.0, 1.0 if cert.is_int else 0.0, 1.0 if cert.is_nonneg else 0.0]
          for kind, idx in (pa, pb):
            if kind == "t" and 0 <= idx < SEQ_PAD:
              ct[bi, idx] = 1.0
            elif kind == "s" and 0 <= idx < KMAX:
              cs[bi, idx] = 1.0

      for bi in range(b):
        final_val, certs = JulietSymbolicExecutor.execute_program(progs[bi], batch_items[bi]["vals"])
        conf = float(np.exp(np.mean(np.log(np.clip(step_confs[bi], 1e-7, 1.0))))) if step_confs[bi] else 0.0
        decoded.append({
          "prog": progs[bi],
          "pred_ans": float(final_val) if final_val is not None else None,
          "valid_exec": final_val is not None,
          "conf": conf,
        })
  finally:
    Tensor.training = prev_training
  return decoded


def grade_single_model_predictions(
  preds: Sequence[Dict[str, object]],
  gold_items: Sequence[Dict[str, object]],
  raw_test_total: int | None = None,
) -> Dict[str, object]:
  """Grade decoded predictions against gold_items (step_op, step_ptr, step_all, valid_exec, ans, AURC)."""
  n = len(gold_items)
  assert len(preds) == n

  tot_steps = 0
  op_hits = 0
  ptr_hits = 0
  all_hits = 0
  valid_cnt = 0
  ans_ok = np.zeros((n,), dtype=np.int32)
  confs = np.zeros((n,), dtype=np.float32)

  for i, (pr, g) in enumerate(zip(preds, gold_items)):
    p_prog = pr["prog"]
    g_prog = g["prog"]
    n_g = len(g_prog)
    # Include STOP step in step_op / step_all just like gsm_trunk_reader.py
    for k in range(n_g):
      tot_steps += 1
      g_op, va, vb = g_prog[k]
      if k < len(p_prog):
        p_op, pa, pb = p_prog[k]
        ok_op = (p_op == g_op)
        ok_a = pa[1] in va.get(pa[0], ())
        ok_b = pb[1] in vb.get(pb[0], ())
        ok_p = ok_a and ok_b
        if ok_op:
          op_hits += 1
        if ok_p:
          ptr_hits += 1
        if ok_op and ok_p:
          all_hits += 1

    if pr["valid_exec"]:
      valid_cnt += 1
      if pr["pred_ans"] is not None and near(float(pr["pred_ans"]), float(g["final"])):
        ans_ok[i] = 1
    confs[i] = float(pr["conf"]) if pr["valid_exec"] else 0.0

  ans_rate = float(ans_ok.mean())
  out: Dict[str, object] = {
    "n": n,
    "step_op": round(op_hits / float(max(1, tot_steps)), 4),
    "step_ptr": round(ptr_hits / float(max(1, tot_steps)), 4),
    "step_all": round(all_hits / float(max(1, tot_steps)), 4),
    "valid_exec": round(valid_cnt / float(max(1, n)), 4),
    "ans": round(ans_rate, 4),
    "aurc": round(compute_aurc(confs, ans_ok), 5),
    "ece": round(compute_ece(confs, ans_ok), 4),
  }
  if raw_test_total is not None:
    out["raw_gsm8k_ans"] = round(ans_rate * (n / float(raw_test_total)), 4)
  return out


def score_panel_a_nonoracle(
  preds_list: Sequence[Sequence[Dict[str, object]]],
  gold_finals: Sequence[float],
  raw_test_total: int = 1319,
) -> Dict[str, object]:
  """SOLE pinned statistical certification bar (Panel A: 3-model consensus on single raw GSM8K question).

  Statistical certification (NOT proof): certifies item i iff all M models execute validly via Juliet
  and agree on the identical final numeric answer within near() tolerance.
  """
  m = len(preds_list)
  n = len(gold_finals)
  assert m >= 2 and all(len(p) == n for p in preds_list)

  unanimous = np.zeros((n,), dtype=np.int32)
  ans_ok = np.zeros((n,), dtype=np.int32)
  panel_conf = np.zeros((n,), dtype=np.float32)

  for i in range(n):
    vals = [preds_list[j][i]["pred_ans"] for j in range(m)]
    valids = [bool(preds_list[j][i]["valid_exec"]) and (vals[j] is not None) for j in range(m)]
    confs = [float(preds_list[j][i]["conf"]) for j in range(m)]

    # Cluster valid answers by numeric equivalence (near)
    clusters: List[List[Tuple[float, float]]] = []
    for j in range(m):
      if not valids[j]:
        continue
      v = float(vals[j])
      placed = False
      for cl in clusters:
        if near(v, cl[0][0]):
          cl.append((v, confs[j]))
          placed = True
          break
      if not placed:
        clusters.append([(v, confs[j])])

    if not clusters:
      continue
    best = max(clusters, key=lambda cl: (len(cl), sum(c for _, c in cl)))
    votes = len(best)
    win_val = best[0][0]
    mean_c = float(np.mean([c for _, c in best]))
    panel_conf[i] = (votes / float(m)) * mean_c
    if votes == m:
      unanimous[i] = 1
    if near(win_val, float(gold_finals[i])):
      ans_ok[i] = 1

  acc_m = unanimous == 1
  n_acc = int(acc_m.sum())
  prec = float(ans_ok[acc_m].mean()) if n_acc > 0 else 0.0
  cov = float(n_acc / float(n))
  fa = int(n_acc - int(ans_ok[acc_m].sum()))
  return {
    "n": n,
    "n_models": m,
    "panel_majority_ans": round(float(ans_ok.mean()), 4),
    "panel_majority_raw_gsm8k_ans": round(float(ans_ok.mean()) * (n / float(raw_test_total)), 4),
    "unanimous_prec": round(prec, 4),
    "unanimous_cov": round(cov, 4),
    "unanimous_count": n_acc,
    "unanimous_false_accepts": fa,
    "aurc": round(compute_aurc(panel_conf, ans_ok), 5),
    "ece": round(compute_ece(panel_conf, ans_ok), 4),
  }

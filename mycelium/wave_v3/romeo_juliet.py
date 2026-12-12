"""Romeo (Wiring Deduction), Matched Flat Baseline (S2-B), & Juliet 5-View Panel (Wave V3 Step 2).

Implements docs/V3_STEP2_PREREG.md §1.3 & §3:
  - RomeoBinder (~125k params, pure tinygrad, ZERO Tensor.gather):
      2-layer Pre-Norm Transformer encoder over tokenized description + 3 learned step queries
      cross-attending to encoded tokens -> structured (op, lhs_ptr, rhs_ptr) logits for steps 0..2.
  - FlatAnswerBaseline (S2-B, matched ~127k params, <2% diff):
      Identical 2-layer Pre-Norm Transformer encoder over [6 ConceptSimplex bus value tokens; description tokens]
      + identical 3-query cross-attention readout -> direct 23-way answer logits in Z_23.
  - evaluate_romeo_juliet_panel:
      Runs Romeo on V=5 independent paraphrase views, executes each candidate wiring strictly through
      FrozenStep1Executor on crowded D_bus=128 bus with Hard-Snap per hop, certifies via 5/5 unanimity
      on a 16-point Schwartz-Zippel functional fingerprint (no gold label access!), and scores functional
      equivalence on a 64-point probe + exact bus value match. Also reports zero-GPU S2-C single-view cutoff.
"""
from __future__ import annotations
import math
from typing import Dict, List, Tuple
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters

from mycelium.wave.exit_gate import compute_ece, evaluate_refusal_gate
from mycelium.wave_v3.bus import FrozenStep1Executor, OP_NOP, OP_SUB, oracle_execute_wiring
from mycelium.wave_v3.deduction_data import DeductionDataset, MAX_SEQ_LEN, VOCAB


def max_coverage_at_precision(confidences: np.ndarray, correct: np.ndarray, target_prec: float = 0.99) -> float:
  """Maximum coverage achieving cumulative precision >= target_prec when sorted by descending confidence."""
  conf = np.asarray(confidences, dtype=np.float64).ravel()
  corr = np.asarray(correct, dtype=np.float64).ravel()
  n = len(conf)
  if n == 0:
    return 0.0
  order = np.argsort(-conf, kind="mergesort")
  cum_acc = np.cumsum(corr[order]) / np.arange(1, n + 1, dtype=np.float64)
  ok = np.where(cum_acc >= target_prec)[0]
  return float((int(ok[-1]) + 1) / float(n)) if len(ok) > 0 else 0.0

_STEP2_CONST_CACHE: Dict[Tuple[str, int, str], Tensor] = {}


def _get_arange(n: int, device: str) -> Tensor:
  key = ("arange", n, device)
  if key not in _STEP2_CONST_CACHE:
    arr = np.arange(n, dtype=np.int32)
    _STEP2_CONST_CACHE[key] = Tensor(arr, device=device, dtype=dtypes.int32, requires_grad=False).realize()
  return _STEP2_CONST_CACHE[key]


def _one_hot(idx: Tensor, num_classes: int) -> Tensor:
  """Zero-gather one-hot encoding safe inside @TinyJit on gfx1201."""
  ar = _get_arange(num_classes, idx.device)
  return (idx.unsqueeze(-1) == ar).cast(dtypes.float32)


def _zero_gather_ce(logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
  """Numerically stable zero-gather cross-entropy loss with optional per-element mask."""
  c = logits.shape[-1]
  oh = _one_hot(targets, c)
  log_p = logits.log_softmax(axis=-1)
  nll = -(oh * log_p).sum(axis=-1)
  if mask is not None:
    m = mask.cast(dtypes.float32)
    return (nll * m).sum() / (m.sum() + 1e-6)
  return nll.mean()


def _init_linear(in_dim: int, out_dim: int, scale: float | None = None) -> Tensor:
  std = (1.0 / math.sqrt(in_dim)) if scale is None else scale
  return Tensor.normal(in_dim, out_dim, mean=0.0, std=std, dtype=dtypes.float32)


class LayerNorm1D:
  def __init__(self, dim: int, eps: float = 1e-5):
    self.w = Tensor.ones(dim, dtype=dtypes.float32)
    self.b = Tensor.zeros(dim, dtype=dtypes.float32)
    self.eps = eps

  def __call__(self, x: Tensor) -> Tensor:
    mu = x.mean(axis=-1, keepdim=True)
    var = ((x - mu) * (x - mu)).mean(axis=-1, keepdim=True)
    return ((x - mu) / (var + self.eps).sqrt()) * self.w + self.b


class PreNormEncoderBlock:
  """Standard Pre-Norm Multi-Head Self-Attention + GELU FFN block (zero-gather, mask-safe)."""

  def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 192, dropout: float = 0.1):
    assert d_model % n_heads == 0
    self.d_model = d_model
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads
    self.dropout = dropout
    self.scale = 1.0 / math.sqrt(self.head_dim)

    self.ln1 = LayerNorm1D(d_model)
    self.qkv_w = _init_linear(d_model, 3 * d_model)
    self.out_w = _init_linear(d_model, d_model, scale=1.0 / math.sqrt(2 * d_model))

    self.ln2 = LayerNorm1D(d_model)
    self.ff1_w = _init_linear(d_model, d_ff)
    self.ff1_b = Tensor.zeros(d_ff, dtype=dtypes.float32)
    self.ff2_w = _init_linear(d_ff, d_model, scale=1.0 / math.sqrt(2 * d_ff))
    self.ff2_b = Tensor.zeros(d_model, dtype=dtypes.float32)

  def __call__(self, x: Tensor, key_pad_mask: Tensor) -> Tensor:
    # x: (B, L, D), key_pad_mask: (B, L) float32 where 1.0 = PAD, 0.0 = valid
    b, l, d = x.shape
    h = self.ln1(x)
    qkv = (h @ self.qkv_w).reshape(b, l, 3, self.n_heads, self.head_dim)
    q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, hd)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)

    attn = (q @ k.transpose(-1, -2)) * self.scale  # (B, H, L, L)
    attn = attn + key_pad_mask.reshape(b, 1, 1, l) * (-1e9)
    w = attn.softmax(axis=-1)
    if self.dropout > 0.0:
      w = w.dropout(self.dropout)
    ctx = (w @ v).transpose(1, 2).reshape(b, l, d)
    ctx = ctx @ self.out_w
    if self.dropout > 0.0:
      ctx = ctx.dropout(self.dropout)
    x = x + ctx

    h2 = self.ln2(x)
    ff = (h2 @ self.ff1_w + self.ff1_b).gelu()
    if self.dropout > 0.0:
      ff = ff.dropout(self.dropout)
    ff = ff @ self.ff2_w + self.ff2_b
    if self.dropout > 0.0:
      ff = ff.dropout(self.dropout)
    return x + ff


class CrossAttnReadoutBlock:
  """Pre-Norm Multi-Head Cross-Attention + FFN from Q learned queries into encoded token sequence."""

  def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, dropout: float = 0.1):
    assert d_model % n_heads == 0
    self.d_model = d_model
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads
    self.dropout = dropout
    self.scale = 1.0 / math.sqrt(self.head_dim)

    self.q_ln = LayerNorm1D(d_model)
    self.kv_ln = LayerNorm1D(d_model)
    self.q_w = _init_linear(d_model, d_model)
    self.kv_w = _init_linear(d_model, 2 * d_model)
    self.out_w = _init_linear(d_model, d_model, scale=1.0 / math.sqrt(2 * d_model))

    self.ff_ln = LayerNorm1D(d_model)
    self.ff1_w = _init_linear(d_model, d_ff)
    self.ff1_b = Tensor.zeros(d_ff, dtype=dtypes.float32)
    self.ff2_w = _init_linear(d_ff, d_model, scale=1.0 / math.sqrt(2 * d_ff))
    self.ff2_b = Tensor.zeros(d_model, dtype=dtypes.float32)

  def __call__(self, q_in: Tensor, mem: Tensor, key_pad_mask: Tensor) -> Tensor:
    # q_in: (B, Q, D), mem: (B, L, D), key_pad_mask: (B, L)
    b, nq, d = q_in.shape
    l = mem.shape[1]
    qh = (self.q_ln(q_in) @ self.q_w).reshape(b, nq, self.n_heads, self.head_dim).transpose(1, 2)
    kv = (self.kv_ln(mem) @ self.kv_w).reshape(b, l, 2, self.n_heads, self.head_dim)
    kh = kv[:, :, 0].transpose(1, 2)
    vh = kv[:, :, 1].transpose(1, 2)

    attn = (qh @ kh.transpose(-1, -2)) * self.scale  # (B, H, Q, L)
    attn = attn + key_pad_mask.reshape(b, 1, 1, l) * (-1e9)
    w = attn.softmax(axis=-1)
    if self.dropout > 0.0:
      w = w.dropout(self.dropout)
    ctx = (w @ vh).transpose(1, 2).reshape(b, nq, d) @ self.out_w
    if self.dropout > 0.0:
      ctx = ctx.dropout(self.dropout)
    q_out = q_in + ctx

    ff = (self.ff_ln(q_out) @ self.ff1_w + self.ff1_b).gelu()
    if self.dropout > 0.0:
      ff = ff.dropout(self.dropout)
    ff = ff @ self.ff2_w + self.ff2_b
    if self.dropout > 0.0:
      ff = ff.dropout(self.dropout)
    return q_out + ff


class RomeoBinder:
  """S2-A: Deduces structured 3-step DAG wiring (op, lhs_ptr, rhs_ptr) from tokenized English description."""

  def __init__(
    self,
    vocab_size: int = len(VOCAB),
    max_seq_len: int = MAX_SEQ_LEN,
    d_model: int = 64,
    n_heads: int = 4,
    d_ff: int = 192,
    n_layers: int = 2,
    dropout: float = 0.1,
  ):
    self.vocab_size = vocab_size
    self.max_seq_len = max_seq_len
    self.d_model = d_model

    self.tok_emb = Tensor.normal(vocab_size, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.pos_emb = Tensor.normal(max_seq_len, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.blocks = [PreNormEncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)]
    self.enc_ln = LayerNorm1D(d_model)

    # 3 learned step queries (step 0, step 1, step 2)
    self.q_step = Tensor.normal(1, 3, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.readout = CrossAttnReadoutBlock(d_model, n_heads, d_ff=128, dropout=dropout)
    self.out_ln = LayerNorm1D(d_model)

    # Structured wiring heads: op in {ADD, SUB, MUL, NOP}, lhs/rhs in {slot 0..5, r0, r1}
    self.op_w = _init_linear(d_model, 4)
    self.op_b = Tensor.zeros(4, dtype=dtypes.float32)
    self.lhs_w = _init_linear(d_model, 8)
    self.lhs_b = Tensor.zeros(8, dtype=dtypes.float32)
    self.rhs_w = _init_linear(d_model, 8)
    self.rhs_b = Tensor.zeros(8, dtype=dtypes.float32)

  def param_count(self) -> int:
    return int(sum(int(np.prod(p.shape)) for p in get_parameters(self)))

  def __call__(self, tokens: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """tokens: (B, L) int32 -> (op_logits (B,3,4), lhs_logits (B,3,8), rhs_logits (B,3,8))."""
    b, l = tokens.shape
    pad_mask = (tokens == 0).cast(dtypes.float32)
    oh = _one_hot(tokens, self.vocab_size)  # (B, L, V)
    x = (oh @ self.tok_emb) + self.pos_emb[:l].unsqueeze(0)
    for blk in self.blocks:
      x = blk(x, pad_mask)
    mem = self.enc_ln(x)

    q = self.q_step.expand(b, 3, self.d_model)
    h = self.out_ln(self.readout(q, mem, pad_mask))  # (B, 3, D)

    op_logits = h @ self.op_w + self.op_b
    lhs_logits = h @ self.lhs_w + self.lhs_b
    rhs_logits = h @ self.rhs_w + self.rhs_b
    return op_logits, lhs_logits, rhs_logits

  def compute_loss(
    self,
    tokens: Tensor,
    gold_ops: Tensor,
    gold_lhs: Tensor,
    gold_rhs: Tensor,
  ) -> Tensor:
    op_logits, lhs_logits, rhs_logits = self(tokens)
    active_mask = (gold_ops != OP_NOP).cast(dtypes.float32)  # (B, 3)
    loss_op = _zero_gather_ce(op_logits, gold_ops)
    loss_lhs = _zero_gather_ce(lhs_logits, gold_lhs, mask=active_mask)
    loss_rhs = _zero_gather_ce(rhs_logits, gold_rhs, mask=active_mask)
    return loss_op + loss_lhs + loss_rhs


class FlatAnswerBaseline:
  """S2-B: Matched-parameter flat Transformer reading [6 ConceptSimplex bus waves; description tokens] -> y in Z_23."""

  def __init__(
    self,
    vocab_size: int = len(VOCAB),
    max_seq_len: int = MAX_SEQ_LEN,
    d_val: int = 22,
    n_slots: int = 6,
    p: int = 23,
    d_model: int = 64,
    n_heads: int = 4,
    d_ff: int = 192,
    n_layers: int = 2,
    dropout: float = 0.1,
  ):
    self.vocab_size = vocab_size
    self.max_seq_len = max_seq_len
    self.d_val = d_val
    self.n_slots = n_slots
    self.p = p
    self.d_model = d_model

    self.tok_emb = Tensor.normal(vocab_size, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.pos_emb = Tensor.normal(max_seq_len, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.val_proj = _init_linear(d_val, d_model)
    self.slot_pos_emb = Tensor.normal(n_slots, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)

    self.blocks = [PreNormEncoderBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)]
    self.enc_ln = LayerNorm1D(d_model)

    # Identical 3-query cross-attention readout capacity to RomeoBinder, pooled to answer logits in Z_23
    self.q_ans = Tensor.normal(1, 3, d_model, mean=0.0, std=0.02, dtype=dtypes.float32)
    self.readout = CrossAttnReadoutBlock(d_model, n_heads, d_ff=128, dropout=dropout)
    self.out_ln = LayerNorm1D(d_model)
    self.ans_w = _init_linear(d_model, p)
    self.ans_b = Tensor.zeros(p, dtype=dtypes.float32)

  def param_count(self) -> int:
    return int(sum(int(np.prod(p.shape)) for p in get_parameters(self)))

  def __call__(self, tokens: Tensor, slot_waves: Tensor) -> Tensor:
    """tokens: (B, L) int32, slot_waves: (B, 6, 22) float32 -> ans_logits (B, 23)."""
    b, l = tokens.shape
    val_toks = (slot_waves @ self.val_proj) + self.slot_pos_emb.unsqueeze(0)  # (B, 6, D)
    oh = _one_hot(tokens, self.vocab_size)
    txt_toks = (oh @ self.tok_emb) + self.pos_emb[:l].unsqueeze(0)  # (B, L, D)

    x = val_toks.cat(txt_toks, dim=1)  # (B, 6+L, D)
    val_pad = Tensor.zeros(b, self.n_slots, device=tokens.device, dtype=dtypes.float32)
    txt_pad = (tokens == 0).cast(dtypes.float32)
    pad_mask = val_pad.cat(txt_pad, dim=1)

    for blk in self.blocks:
      x = blk(x, pad_mask)
    mem = self.enc_ln(x)

    q = self.q_ans.expand(b, 3, self.d_model)
    h = self.out_ln(self.readout(q, mem, pad_mask)).mean(axis=1)  # (B, D)
    return h @ self.ans_w + self.ans_b

  def compute_loss(self, tokens: Tensor, slot_waves: Tensor, gold_y: Tensor) -> Tensor:
    logits = self(tokens, slot_waves)
    return _zero_gather_ce(logits, gold_y)


def _np_softmax(x: np.ndarray) -> np.ndarray:
  m = x.max(axis=-1, keepdims=True)
  e = np.exp(x - m)
  return e / (e.sum(axis=-1, keepdims=True) + 1e-12)


def _predict_romeo_views(
  model: RomeoBinder,
  tokens_nv: np.ndarray,
  batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Run RomeoBinder in eval mode over (N, V, L) tokens -> (ops, lhs, rhs, conf) of shape (N, V, 3) & (N, V)."""
  n, v, l = tokens_nv.shape
  flat_toks = tokens_nv.reshape(n * v, l)
  total = n * v

  ops_out = np.zeros((total, 3), dtype=np.int32)
  lhs_out = np.zeros((total, 3), dtype=np.int32)
  rhs_out = np.zeros((total, 3), dtype=np.int32)
  conf_out = np.zeros((total,), dtype=np.float32)

  prev_training = Tensor.training
  Tensor.training = False
  try:
    for start in range(0, total, batch_size):
      end = min(start + batch_size, total)
      bt = Tensor(flat_toks[start:end], dtype=dtypes.int32)
      op_l, lhs_l, rhs_l = model(bt)
      op_np = op_l.numpy()
      lhs_np = lhs_l.numpy()
      rhs_np = rhs_l.numpy()

      op_p = _np_softmax(op_np)
      lhs_p = _np_softmax(lhs_np)
      rhs_p = _np_softmax(rhs_np)

      op_i = op_p.argmax(axis=-1).astype(np.int32)
      lhs_i = lhs_p.argmax(axis=-1).astype(np.int32)
      rhs_i = rhs_p.argmax(axis=-1).astype(np.int32)

      ops_out[start:end] = op_i
      lhs_out[start:end] = lhs_i
      rhs_out[start:end] = rhs_i

      op_max = op_p.max(axis=-1)
      lhs_max = lhs_p.max(axis=-1)
      rhs_max = rhs_p.max(axis=-1)

      # Per-view confidence: geometric mean over active decision probabilities (op always; lhs/rhs when op != NOP)
      for bi in range(end - start):
        probs = []
        for m in range(3):
          probs.append(float(op_max[bi, m]))
          if op_i[bi, m] != OP_NOP:
            probs.append(float(lhs_max[bi, m]))
            probs.append(float(rhs_max[bi, m]))
        conf_out[start + bi] = float(np.exp(np.mean(np.log(np.clip(probs, 1e-7, 1.0)))))
  finally:
    Tensor.training = prev_training

  return (
    ops_out.reshape(n, v, 3),
    lhs_out.reshape(n, v, 3),
    rhs_out.reshape(n, v, 3),
    conf_out.reshape(n, v),
  )


def evaluate_romeo_juliet_panel(
  model: RomeoBinder,
  dataset: DeductionDataset,
  executor: FrozenStep1Executor,
  probe_seed: int = 9001,
  batch_size: int = 128,
) -> Dict[str, object]:
  """Evaluate S2-A (5-view Juliet panel) and S2-C (zero-GPU view-0 cutoff) on one DeductionDataset split.

  All candidate wirings are executed STRICTLY through FrozenStep1Executor (crowded D_bus=128 bus +
  frozen Step-1 Householder matrices + Hard-Snap per hop). Functional equivalence is graded over 64
  deterministic Z_23^6 probe inputs AND exact answer match on dataset.slot_vals (docs/V3_STEP2_PREREG.md §1.4).
  """
  n = len(dataset)
  v_count = int(dataset.tokens.shape[1])
  p = executor.p
  rng_probe = np.random.default_rng(probe_seed)
  probe_64 = rng_probe.integers(0, p, size=(64, 6), dtype=np.int32)
  # First 16 points of an independent seed serve as Juliet's test-time 16-pt functional fingerprint
  probe_16 = np.random.default_rng(probe_seed + 1337).integers(0, p, size=(16, 6), dtype=np.int32)

  ops_nv, lhs_nv, rhs_nv, conf_nv = _predict_romeo_views(model, dataset.tokens, batch_size=batch_size)

  # Arrays for S2-A (5-view panel) and S2-C (view-0 cutoff)
  s2a_func_ok = np.zeros((n,), dtype=np.int32)
  s2a_val_ok = np.zeros((n,), dtype=np.int32)
  s2a_accept5 = np.zeros((n,), dtype=np.int32)
  s2a_conf = np.zeros((n,), dtype=np.float32)
  s2a_votes = np.zeros((n,), dtype=np.int32)

  s2c_func_ok = np.zeros((n,), dtype=np.int32)
  s2c_val_ok = np.zeros((n,), dtype=np.int32)
  s2c_conf = conf_nv[:, 0].astype(np.float32)

  has_sub = np.zeros((n,), dtype=np.int32)
  false_accept_examples: List[Dict[str, object]] = []

  # Precompute probe_16 + problem slot_vals batch helper
  for i in range(n):
    gold_steps = [(int(dataset.gold_ops[i, m]), int(dataset.gold_lhs[i, m]), int(dataset.gold_rhs[i, m])) for m in range(3)]
    has_sub[i] = 1 if any(op == OP_SUB for op, _, _ in gold_steps) else 0
    gold_probe_64 = oracle_execute_wiring(probe_64, gold_steps, p=p)
    gold_y = int(dataset.gold_y[i])
    x_prob = dataset.slot_vals[i : i + 1]

    # Execute all V=5 views on [probe_16; x_prob] via FrozenStep1Executor (ZERO gold label access!)
    x_17 = np.concatenate([probe_16, x_prob], axis=0)  # (17, 6)
    clusters: Dict[Tuple[int, ...], List[Tuple[int, float, int, List[Tuple[int, int, int]]]]] = {}
    view0_steps: List[Tuple[int, int, int]] = []
    view0_y = 0

    for v in range(v_count):
      steps_v = [(int(ops_nv[i, v, m]), int(lhs_nv[i, v, m]), int(rhs_nv[i, v, m])) for m in range(3)]
      out_17 = executor.execute_wiring(x_17, steps_v)
      fp = tuple(int(z) for z in out_17[:16])
      yv = int(out_17[16])
      cv = float(conf_nv[i, v])
      if v == 0:
        view0_steps = steps_v
        view0_y = yv
      clusters.setdefault(fp, []).append((v, cv, yv, steps_v))

    # Winning cluster: max vote count, tie-break by sum of Romeo confidences
    best_items = max(clusters.values(), key=lambda items: (len(items), sum(it[1] for it in items)))
    votes = len(best_items)
    best_rep = max(best_items, key=lambda it: it[1])
    win_y = best_rep[2]
    win_steps = best_rep[3]
    mean_c = float(np.mean([it[1] for it in best_items]))

    s2a_votes[i] = votes
    s2a_accept5[i] = 1 if votes == v_count else 0
    s2a_conf[i] = (votes / float(v_count)) * mean_c

    # Grade S2-A winning wiring on 64-pt Schwartz-Zippel probe + exact bus answer
    win_probe_64 = executor.execute_wiring(probe_64, win_steps)
    win_fe = bool(np.array_equal(win_probe_64, gold_probe_64) and (win_y == gold_y))
    s2a_func_ok[i] = 1 if win_fe else 0
    s2a_val_ok[i] = 1 if (win_y == gold_y) else 0

    # Grade S2-C (view 0 only)
    v0_probe_64 = win_probe_64 if (view0_steps == win_steps) else executor.execute_wiring(probe_64, view0_steps)
    v0_fe = bool(np.array_equal(v0_probe_64, gold_probe_64) and (view0_y == gold_y))
    s2c_func_ok[i] = 1 if v0_fe else 0
    s2c_val_ok[i] = 1 if (view0_y == gold_y) else 0

    if s2a_accept5[i] == 1 and not win_fe and len(false_accept_examples) < 10:
      false_accept_examples.append({
        "idx": int(i),
        "is_depth3": int(dataset.is_depth3[i]),
        "is_fork": int(dataset.is_fork[i]),
        "has_sub": int(has_sub[i]),
        "gold_steps": gold_steps,
        "pred_steps": win_steps,
      })

  # Aggregate summary metrics
  acc5_mask = s2a_accept5 == 1
  n_acc5 = int(acc5_mask.sum())
  prec5_fe = float(s2a_func_ok[acc5_mask].mean()) if n_acc5 > 0 else 0.0
  prec5_val = float(s2a_val_ok[acc5_mask].mean()) if n_acc5 > 0 else 0.0
  cov5 = float(n_acc5 / float(n))

  s2a_gate = evaluate_refusal_gate(s2a_conf, s2a_func_ok)
  s2c_gate = evaluate_refusal_gate(s2c_conf, s2c_func_ok)

  # Subgroup breakdown for Kill Rule 1/2 diagnostics
  def _sub_acc(arr: np.ndarray, mask: np.ndarray) -> float:
    return round(float(arr[mask].mean()), 4) if int(mask.sum()) > 0 else 0.0

  m_d2 = dataset.is_depth3 == 0
  m_d3c = (dataset.is_depth3 == 1) & (dataset.is_fork == 0)
  m_d3f = (dataset.is_depth3 == 1) & (dataset.is_fork == 1)
  m_sub = has_sub == 1
  m_nosub = has_sub == 0

  return {
    "n": n,
    "S2_A": {
      "func_equiv": round(float(s2a_func_ok.mean()), 4),
      "val_exact": round(float(s2a_val_ok.mean()), 4),
      "unanimous_5of5_precision_fe": round(prec5_fe, 4),
      "unanimous_5of5_precision_val": round(prec5_val, 4),
      "unanimous_5of5_coverage": round(cov5, 4),
      "unanimous_5of5_count": n_acc5,
      "unanimous_5of5_false_accepts": int(n_acc5 - int(s2a_func_ok[acc5_mask].sum())),
      "ece": round(compute_ece(s2a_conf, s2a_func_ok), 4),
      "aurc": round(float(s2a_gate["aurc"]), 5),
      "cov_at_99": round(max_coverage_at_precision(s2a_conf, s2a_func_ok, 0.99), 4),
      "mean_votes": round(float(s2a_votes.mean()), 3),
      "by_topology": {
        "depth2_chain": _sub_acc(s2a_func_ok, m_d2),
        "depth3_chain": _sub_acc(s2a_func_ok, m_d3c),
        "depth3_fork": _sub_acc(s2a_func_ok, m_d3f),
        "with_sub": _sub_acc(s2a_func_ok, m_sub),
        "no_sub": _sub_acc(s2a_func_ok, m_nosub),
      },
      "false_accept_examples": false_accept_examples,
    },
    "S2_C_single_view": {
      "func_equiv": round(float(s2c_func_ok.mean()), 4),
      "val_exact": round(float(s2c_val_ok.mean()), 4),
      "ece": round(compute_ece(s2c_conf, s2c_func_ok), 4),
      "aurc": round(float(s2c_gate["aurc"]), 5),
      "cov_at_99": round(max_coverage_at_precision(s2c_conf, s2c_func_ok, 0.99), 4),
    },
    # Raw arrays for cross-split OOD aggregation (D5 & D7)
    "_raw": {
      "s2a_func_ok": s2a_func_ok,
      "s2a_val_ok": s2a_val_ok,
      "s2a_accept5": s2a_accept5,
      "s2a_conf": s2a_conf,
      "s2c_func_ok": s2c_func_ok,
      "s2c_conf": s2c_conf,
    },
  }


def evaluate_flat_baseline(
  model: FlatAnswerBaseline,
  dataset: DeductionDataset,
  phi_np: np.ndarray,
  batch_size: int = 128,
) -> Dict[str, float]:
  """Evaluate S2-B (FlatAnswerBaseline) on view 0 AND 5-view probability average (gives S2-B both!)."""
  n, v_count, l = dataset.tokens.shape
  prev_training = Tensor.training
  Tensor.training = False
  try:
    probs_all = np.zeros((n, v_count, model.p), dtype=np.float32)
    for v in range(v_count):
      for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bt = Tensor(dataset.tokens[start:end, v], dtype=dtypes.int32)
        sw = Tensor(phi_np[dataset.slot_vals[start:end]], dtype=dtypes.float32)
        logits = model(bt, sw).numpy()
        probs_all[start:end, v] = _np_softmax(logits)
  finally:
    Tensor.training = prev_training

  pred_v0 = probs_all[:, 0].argmax(axis=-1)
  pred_5v = probs_all.mean(axis=1).argmax(axis=-1)
  return {
    "n": n,
    "val_exact_view0": round(float((pred_v0 == dataset.gold_y).mean()), 4),
    "val_exact_5view_avg": round(float((pred_5v == dataset.gold_y).mean()), 4),
  }

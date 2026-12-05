"""Calibrated Exit Bookend, Refusal Gate, and Risk-Coverage / ECE Metrics (Section 1G).

Aggregates the stationary Tier 7 anchor and the append-only Per-Breath Notebook
(B, 6, D) + c_k into task readout logits and a calibrated exit confidence c in [0, 1].
"""
from __future__ import annotations
import math
from typing import Tuple
import numpy as np
from tinygrad import Tensor, dtypes
from mycelium.wave.complex_tensor import ComplexTensor


class CalibratedExitGate:
  """Aggregates Tier 7 anchor + Per-Breath Notebook -> (task_logits, c_exit, c_logit)."""

  def __init__(self, dim: int, out_dim: int, n_breaths: int = 6, conf_dropout: float = 0.0, extra_conf_dim: int = 0):
    self.dim = dim
    self.out_dim = out_dim
    self.n_breaths = n_breaths
    self.conf_dropout = float(conf_dropout)
    self.extra_conf_dim = int(extra_conf_dim)

    # Direct highway projection from Tier 7 + all K notebook rows (no vanishing path!)
    # Input feature dim = 2 * dim * (1 + n_breaths) + n_breaths (for c_k)
    in_feat = 2 * dim * (1 + n_breaths) + n_breaths
    scale = 1.0 / math.sqrt(in_feat)

    self.readout_w = (Tensor.randn(in_feat, out_dim, dtype=dtypes.float32) * scale).contiguous()
    self.readout_b = Tensor.zeros(out_dim, dtype=dtypes.float32, requires_grad=True)
    self.readout_w.requires_grad = True

    # Calibrated confidence head (notebook + optional detached digit-certainty features)
    conf_in = in_feat + self.extra_conf_dim
    conf_scale = 1.0 / math.sqrt(conf_in)
    self.conf_w = (Tensor.randn(conf_in, 1, dtype=dtypes.float32) * conf_scale).contiguous()
    self.conf_b = Tensor.zeros(1, dtype=dtypes.float32, requires_grad=True)
    self.conf_w.requires_grad = True

  def __call__(
    self,
    tier7_anchor: ComplexTensor,
    notebook: ComplexTensor,
    notebook_c: Tensor,
    extra_conf_feat: Tensor | None = None,
  ) -> Tuple[Tensor, Tensor, Tensor]:
    """Return (logits (B, out_dim), c_exit (B,), c_logit (B,))."""
    bsz = tier7_anchor.shape[0]
    nb_flat_re = notebook.re.reshape(bsz, -1)
    nb_flat_im = notebook.im.reshape(bsz, -1)
    feat = Tensor.cat(tier7_anchor.re, tier7_anchor.im, nb_flat_re, nb_flat_im, notebook_c, dim=-1)
    logits = feat @ self.readout_w + self.readout_b
    conf_feat = feat.dropout(self.conf_dropout) if self.conf_dropout > 0.0 else feat
    if extra_conf_feat is not None:
      conf_feat = Tensor.cat(conf_feat, extra_conf_feat, dim=-1)
    c_logit = (conf_feat @ self.conf_w).squeeze(-1) + self.conf_b
    c_exit = c_logit.sigmoid()
    return logits, c_exit, c_logit


def compute_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
  """Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
  conf = np.asarray(confidences, dtype=np.float64).ravel()
  corr = np.asarray(correct, dtype=np.float64).ravel()
  n = len(conf)
  if n == 0:
    return 0.0
  edges = np.linspace(0.0, 1.0, n_bins + 1)
  ece = 0.0
  for i in range(n_bins):
    lo, hi = edges[i], edges[i + 1]
    if i == n_bins - 1:
      mask = (conf >= lo) & (conf <= hi)
    else:
      mask = (conf >= lo) & (conf < hi)
    cnt = int(mask.sum())
    if cnt > 0:
      ece += (cnt / n) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
  return float(ece)


def compute_aurc(confidences: np.ndarray, correct: np.ndarray) -> float:
  """Area Under the Risk-Coverage curve (lower is better; random refusal = 1 - accuracy)."""
  conf = np.asarray(confidences, dtype=np.float64).ravel()
  corr = np.asarray(correct, dtype=np.float64).ravel()
  n = len(conf)
  if n == 0:
    return 0.0
  order = np.argsort(-conf, kind="mergesort")
  sorted_err = 1.0 - corr[order]
  cum_err = np.cumsum(sorted_err)
  ks = np.arange(1, n + 1, dtype=np.float64)
  risks = cum_err / ks
  return float(risks.mean())


def random_refusal_aurc(correct: np.ndarray) -> float:
  """Expected AURC of an uninformative (random) refusal gate = overall error rate."""
  corr = np.asarray(correct, dtype=np.float64).ravel()
  return float(1.0 - corr.mean()) if len(corr) > 0 else 0.0


def evaluate_refusal_gate(
  confidences: np.ndarray,
  correct: np.ndarray,
  refuse_thresh: float = 0.5,
) -> dict:
  """Evaluate coverage, accepted precision, AURC, random AURC, and ECE."""
  conf = np.asarray(confidences, dtype=np.float64).ravel()
  corr = np.asarray(correct, dtype=np.float64).ravel()
  accepted = conf >= refuse_thresh
  cov = float(accepted.mean()) if len(conf) > 0 else 0.0
  prec = float(corr[accepted].mean()) if accepted.any() else 1.0
  return {
    "coverage": cov,
    "accepted_precision": prec,
    "overall_accuracy": float(corr.mean()) if len(corr) > 0 else 0.0,
    "aurc": compute_aurc(conf, corr),
    "random_aurc": random_refusal_aurc(corr),
    "ece": compute_ece(conf, corr),
  }

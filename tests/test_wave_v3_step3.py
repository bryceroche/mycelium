"""Contract & Zero-Oracle Audit tests for Wave V3 Step 3 GSM8K Readers on R9700.

Run via:
  JIT=2 DEV=PCI+AMD PYTHONPATH=. .venv/bin/python -c "import tests.test_wave_v3_step3 as t; ..."
"""
from __future__ import annotations
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.optim import AdamW
from tinygrad.nn.state import get_parameters

from mycelium.wave_v3.gsm8k_mining import DEFAULT_STU_STATES_PATH, load_gsmb_splits
from mycelium.wave_v3.romeo_gsm import (
  GSM8KPointerReader,
  build_scratch_vocab,
  decode_programs_nonoracle,
  grade_single_model_predictions,
  prepare_batch_arrays,
  score_panel_a_nonoracle,
  strip_gold_for_nonoracle_eval,
)


def test_step3_param_parity_and_zero_oracle_guard():
  Tensor.manual_seed(2026)
  m_ctrl = GSM8KPointerReader(mode="ctrl", in_mode="stu")
  m_wave = GSM8KPointerReader(mode="wave", in_mode="stu")
  m_conv = GSM8KPointerReader(mode="conv_wave", in_mode="stu")

  p_c, p_w, p_a = m_ctrl.param_count(), m_wave.param_count(), m_conv.param_count()
  print(f"  Params: S3-Ctrl={p_c:,} | S3-A(Wave)={p_w:,} | S3-Arch(ConvWave)={p_a:,}", flush=True)
  # S3-Ctrl vs S3-A differ by < 1% (only 3*128 cert_proj + 64 role_phi + 2 consumed bias scalars!)
  assert abs(p_w - p_c) / float(p_c) < 0.01, f"S3-A vs S3-Ctrl parity breach: {p_w} vs {p_c}"
  assert abs(p_a - p_w) / float(p_w) < 0.06, f"S3-Arch vs S3-A parity breach: {p_a} vs {p_w}"

  # Zero-Oracle Audit Guard: MUST reject any input containing gold 'prog' or 'final'
  splits = load_gsmb_splits()
  stu_states = np.load(DEFAULT_STU_STATES_PATH, mmap_mode="r")
  leaky_items = splits["TEST"][:4]
  raised = False
  try:
    decode_programs_nonoracle(m_wave, leaky_items, stu_states, batch_size=4)
  except AssertionError as e:
    raised = "ZERO-ORACLE VIOLATION" in str(e)
  assert raised, "Zero-Oracle Audit Guard failed to reject leaky gold keys!"


def test_step3_train_step_and_panel_a_on_r9700():
  splits = load_gsmb_splits()
  stu_states = np.load(DEFAULT_STU_STATES_PATH, mmap_mode="r")
  tr_batch = splits["TRAIN"][:8]
  te_batch = splits["TEST"][:8]
  te_raw = strip_gold_for_nonoracle_eval(te_batch)

  preds_all = []
  for mode in ("ctrl", "wave", "conv_wave"):
    Tensor.manual_seed(2026)
    model = GSM8KPointerReader(mode=mode, in_mode="stu")
    params = get_parameters(model)
    Tensor.realize(*params)
    opt = AdamW(params, lr=1e-3, weight_decay=1e-2)

    arrs = prepare_batch_arrays(tr_batch, stu_states, in_mode="stu", include_gold=True)
    with Tensor.train():
      opt.zero_grad()
      loss = model.compute_loss(
        Tensor(arrs["x_in"], dtype=dtypes.float32),
        Tensor(arrs["is_num"], dtype=dtypes.float32),
        Tensor(arrs["is_name"], dtype=dtypes.float32),
        Tensor(arrs["pad_mask"], dtype=dtypes.float32),
        Tensor(arrs["num_mask"], dtype=dtypes.float32),
        Tensor(arrs["tok_ticks"], dtype=dtypes.float32),
        Tensor(arrs["step_ticks"], dtype=dtypes.float32),
        Tensor(arrs["prev_ops"], dtype=dtypes.int32),
        Tensor(arrs["prev_certs"], dtype=dtypes.float32),
        Tensor(arrs["consumed_tok"], dtype=dtypes.float32),
        Tensor(arrs["consumed_step"], dtype=dtypes.float32),
        Tensor(arrs["gold_ops"], dtype=dtypes.int32),
        Tensor(arrs["op_mask"], dtype=dtypes.float32),
        Tensor(arrs["ptr_mask"], dtype=dtypes.float32),
        Tensor(arrs["valid_a"], dtype=dtypes.float32),
        Tensor(arrs["valid_b"], dtype=dtypes.float32),
      )
      loss.backward()
      opt.step()
      lv = float(loss.numpy())
      assert np.isfinite(lv), f"Non-finite loss for mode={mode}: {lv}"
      print(f"  mode={mode:9s} step1 loss={lv:.4f}", flush=True)

    pr = decode_programs_nonoracle(model, te_raw, stu_states, batch_size=8)
    rep = grade_single_model_predictions(pr, te_batch, raw_test_total=1319)
    assert "step_op" in rep and "step_ptr" in rep and "step_all" in rep and "raw_gsm8k_ans" in rep
    preds_all.append(pr)

  # Panel A consensus smoke check
  pa = score_panel_a_nonoracle(preds_all, [float(it["final"]) for it in te_batch])
  assert pa["n"] == 8 and pa["n_models"] == 3

  # Scratch diagnostic mode smoke check
  vocab = build_scratch_vocab(splits["TRAIN"])
  m_scr = GSM8KPointerReader(mode="wave", in_mode="scratch")
  arrs_s = prepare_batch_arrays(tr_batch, None, in_mode="scratch", scratch_vocab=vocab, include_gold=True)
  with Tensor.train():
    loss_s = m_scr.compute_loss(
      Tensor(arrs_s["x_in"], dtype=dtypes.int32),
      Tensor(arrs_s["is_num"], dtype=dtypes.float32),
      Tensor(arrs_s["is_name"], dtype=dtypes.float32),
      Tensor(arrs_s["pad_mask"], dtype=dtypes.float32),
      Tensor(arrs_s["num_mask"], dtype=dtypes.float32),
      Tensor(arrs_s["tok_ticks"], dtype=dtypes.float32),
      Tensor(arrs_s["step_ticks"], dtype=dtypes.float32),
      Tensor(arrs_s["prev_ops"], dtype=dtypes.int32),
      Tensor(arrs_s["prev_certs"], dtype=dtypes.float32),
      Tensor(arrs_s["consumed_tok"], dtype=dtypes.float32),
      Tensor(arrs_s["consumed_step"], dtype=dtypes.float32),
      Tensor(arrs_s["gold_ops"], dtype=dtypes.int32),
      Tensor(arrs_s["op_mask"], dtype=dtypes.float32),
      Tensor(arrs_s["ptr_mask"], dtype=dtypes.float32),
      Tensor(arrs_s["valid_a"], dtype=dtypes.float32),
      Tensor(arrs_s["valid_b"], dtype=dtypes.float32),
    )
    assert np.isfinite(float(loss_s.numpy()))

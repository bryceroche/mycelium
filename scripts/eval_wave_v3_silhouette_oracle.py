"""Mechanism read §5 of docs/V3_SILHOUETTE_PREREG.md: decode S3-Sil's k=0 step with the GOLD op type as the silhouette vs its
own committed type; report P(M) under each (pointers only). Eval-only; strict checkpoint load. GPU (inference only)."""
import json, sys
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import load_state_dict
from eval_wave_v3_step3_ums_8cell import _match_step
from mycelium.wave_v3.gsm8k_mining import load_gsmb_splits
from mycelium.wave_v3.romeo_gsm import (GSM8KPointerReader, prepare_batch_arrays, strip_gold_for_nonoracle_eval, decode_unified_ptr,
  KMAX, SEQ_PAD, N_OPS, OP_TO_ID)
from run_wave_v3_step3 import DEFAULT_STU_STATES_PATH

sp = load_gsmb_splits(); test = sp["TEST"]; stu = np.load(DEFAULT_STU_STATES_PATH, mmap_mode="r")
res = {}
for seed in (2026, 2027):
  Tensor.manual_seed(seed); m = GSM8KPointerReader(mode="sil", in_mode="stu", dropout=0.20)
  ck = np.load(f"results/wave_v3_step3_S3_Sil_seed{seed}.npz")
  load_state_dict(m, {k: Tensor(ck[k]) for k in ck.files}, strict=True)
  Tensor.training = False
  raw = strip_gold_for_nonoracle_eval(test); Mown, Mor, Uown = [], [], []
  for s0 in range(0, len(test), 64):
    items, gold = raw[s0:s0 + 64], test[s0:s0 + 64]; b = len(items)
    a = prepare_batch_arrays(items, stu, in_mode="stu", include_gold=False)
    T = lambda k, dt=dtypes.float32: Tensor(a[k], dtype=dt)
    mem = m.encode_question(T("x_in"), T("is_num"), T("is_name"), T("pad_mask"))
    args = (mem, T("pad_mask"), T("num_mask"), T("tok_ticks"), T("step_ticks"), Tensor(np.full((b, KMAX), 5, np.int32)),
            Tensor.zeros(b, KMAX, 3), Tensor.zeros(b, KMAX, SEQ_PAD), Tensor.zeros(b, KMAX, KMAX))
    op, pa, pb = m.decode_steps_from_mem(*args)
    g = np.zeros((b, KMAX, N_OPS), np.float32)
    for i, it in enumerate(gold): g[i, :, OP_TO_ID[it["prog"][0][0]]] = 1.0
    _, pa2, pb2 = m.decode_steps_from_mem(*args, sil_type=Tensor(g))
    opk, ia, ib, ia2, ib2 = [x[:, 0].numpy().argmax(-1) for x in (op, pa, pb, pa2, pb2)]
    for i, it in enumerate(gold):
      gs = it["prog"][0]; p = lambda x: decode_unified_ptr(int(x), seq_len=SEQ_PAD, kmax=KMAX)
      Uown.append(int(opk[i] == OP_TO_ID[gs[0]]))
      Mown.append(_match_step((gs[0], p(ia[i]), p(ib[i])), gs)[1]); Mor.append(_match_step((gs[0], p(ia2[i]), p(ib2[i])), gs)[1])
  U, Mo, Mg = map(np.array, (Uown, Mown, Mor))
  res[seed] = {"P_M_own": float(Mo.mean()), "P_M_oracle": float(Mg.mean()), "diff_pts": float(100 * (Mg.mean() - Mo.mean())),
               "diff_pts_where_own_op_wrong": float(100 * (Mg[U == 0].mean() - Mo[U == 0].mean())), "n": int(len(U))}
  print(seed, res[seed], flush=True)
json.dump(res, open("docs/artifacts/wave_v3_silhouette_oracle.json", "w"), indent=1)

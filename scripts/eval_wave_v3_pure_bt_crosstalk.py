"""Autopsy (docs/LEDGER.md 12-12): bus read vs clean read on banked pure-BT checkpoints, TEST, teacher-forced."""
import json, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_state_dict, load_state_dict
from mycelium.wave_v3.gsm8k_mining import load_gsmb_splits, DEFAULT_STU_STATES_PATH
from mycelium.wave_v3.romeo_gsm import prepare_batch_arrays
from mycelium.wave_v3.pure_bt import PureBTDecoder
test = load_gsmb_splits()["TEST"]; st = np.load(DEFAULT_STU_STATES_PATH, mmap_mode="r"); out = {}
for arm, mode in (("S3_PBTD_seed2026", "pbtd"), ("S3_PBT_seed2026", "pbt")):
  m = PureBTDecoder(mode=mode, dropout=0.0); ck = np.load(f"results/wave_v3_step3_{arm}.npz")
  sd = get_state_dict(m); assert set(sd) == set(ck.files), "strict key mismatch"
  load_state_dict(m, {k: Tensor(ck[k]) for k in ck.files}, strict=True)
  hit = {False: [0, 0], True: [0, 0]}; corr = []
  for i in range(0, len(test), 64):
    A = prepare_batch_arrays(test[i:i + 64], st, include_gold=True)
    T = {k: Tensor(v, dtype=dtypes.int32 if k in ("prev_ops", "gold_ops") else dtypes.float32) for k, v in A.items()}
    mem = m.encode_question(T["x_in"], T["is_num"], T["is_name"], T["pad_mask"])
    lg = {}
    for clean in (False, True):
      m.clean_read = clean
      _, pa, pb = m.decode_steps_from_mem(mem, *[T[k] for k in ("pad_mask", "num_mask", "tok_ticks", "step_ticks", "prev_ops", "prev_certs", "consumed_tok", "consumed_step")])
      pa, pb = pa.numpy(), pb.numpy(); lg[clean] = (pa, pb)
      act = A["ptr_mask"] > 0
      for P, V in ((pa, A["valid_a"]), (pb, A["valid_b"])):
        pick = P.argmax(-1); h = np.take_along_axis(V, pick[..., None], -1)[..., 0] > 0
        hit[clean][0] += int(h[act].sum()); hit[clean][1] += int(act.sum())
    for j in (0, 1):
      bus, cl = lg[False][j], lg[True][j]; ok = (bus > -1e6) & (cl > -1e6) & (A["ptr_mask"] > 0)[..., None]
      corr.append(np.corrcoef(bus[ok], cl[ok])[0, 1])
  r = {k: hit[k][0] / hit[k][1] for k in hit}
  out[arm] = {"bus_hit": r[False], "clean_hit": r[True], "clean_minus_bus": r[True] - r[False], "noise_share": float(1 - np.mean(corr) ** 2), "n": hit[False][1]}
  print(arm, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[arm].items()}, flush=True)
out["CROSSTALK_BINDS"] = all(out[a]["clean_minus_bus"] >= 0.05 for a in ("S3_PBTD_seed2026", "S3_PBT_seed2026"))
json.dump(out, open("docs/artifacts/wave_v3_pure_bt_crosstalk.json", "w"), indent=1); print("CROSSTALK_BINDS:", out["CROSSTALK_BINDS"])

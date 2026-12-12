"""Canonical BT verdict (docs/V3_CANONICAL_BT_PREREG.md §3): CR-1 starvation, CR-2 reflections, CR-3 parity."""
import json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from mycelium.wave_v3.gsm8k_mining import load_gsmb_splits
from eval_wave_v3_clocks_lens_census import census
test = load_gsmb_splits()["TEST"]
def rd(a):
  d = json.load(open(f"results/wave_v3_step3_{a}.json")); c = Counter(st[0] for pr in d["test_preds"] for st in pr["prog"]); n = sum(c.values())
  return {"test": d["splits"]["TEST"], "orig_step_all": d["splits"]["ORIG"]["step_all"], "n_params": d["n_params"],
          "pred_ops": {k: v / n for k, v in c.items()}, "census_u1": census(a, test)["u1"]}
C, P, R, D = ["S3_Ctrl_seed2026", "S3_Ctrl_seed2027"], ["S3_PBT_seed2026", "S3_PBT_seed2027"], ["S3_PBTR_seed2026", "S3_PBTR_seed2027"], "S3_PBTD_seed2026"
A = {a: rd(a) for a in C + P + R + [D]}
m = lambda arms, k: float(np.mean([A[a]["test"][k] for a in arms]))
cr1 = A[D]["test"]["step_all"] - m(P, "step_all") >= 0.050 and A[D]["test"]["step_op"] - m(P, "step_op") >= 0.050
d2 = m(R, "step_all") - A[D]["test"]["step_all"]; cr2 = "HELPS" if d2 >= 0.020 else "HURTS" if d2 <= -0.020 else "EQUIVALENT"
cr3 = m(R, "step_all") >= m(C, "step_all") - 0.020
out = {"arms": A, "pbtd_minus_pbt_step_all": A[D]["test"]["step_all"] - m(P, "step_all"), "pbtd_minus_pbt_step_op": A[D]["test"]["step_op"] - m(P, "step_op"),
       "pbtr_minus_pbtd_step_all": d2, "pbtr_minus_ctrl_step_all": m(R, "step_all") - m(C, "step_all"), "bars": {"CR-1": cr1, "CR-2": cr2, "CR-3": cr3}}
json.dump(out, open("docs/artifacts/wave_v3_canonical_bt_verdict.json", "w"), indent=1)
for a, r in A.items():
  t = r["test"]; print(f"{a:18s} params {r['n_params']:>9,} step_op {t['step_op']:.4f} step_ptr {t['step_ptr']:.4f} step_all {t['step_all']:.4f} ORIG {r['orig_step_all']:.4f} | x-share {r['pred_ops'].get('*', 0):.2f} | SOURCE {r['census_u1']['SOURCE']:.3f} ADDRESS {r['census_u1']['ADDRESS']:.3f}")
print({k: round(v, 4) for k, v in out.items() if k not in ("arms", "bars")}, out["bars"])

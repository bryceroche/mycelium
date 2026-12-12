"""Pure BT verdict (docs/V3_PURE_BT_PREREG.md §4): PB-1 parity, PB-2 dataflow, PB-3 messages; census classes reported."""
import json, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from mycelium.wave_v3.gsm8k_mining import load_gsmb_splits
from eval_wave_v3_step3_ums_8cell import _match_step
from eval_wave_v3_clocks_lens_census import census

test = load_gsmb_splits()["TEST"]
def rd(arm):
  d = json.load(open(f"results/wave_v3_step3_{arm}.json")); r = {"m": d["splits"]["TEST"], "n_params": d["n_params"]}
  for name, sel in (("k0", lambda k: k == 0), ("k1", lambda k: k >= 1)):
    M = [m for pr, g in zip(d["test_preds"], test) for k, (ps, gs) in enumerate(zip(pr["prog"], g["prog"])) if sel(k)
         for u, m in [_match_step(ps, gs)] if u == 1]
    r[f"pm_u1_{name}"], r[f"n_u1_{name}"] = float(np.mean(M)), len(M)
  r["census_u1"] = census(arm, test)["u1"]; return r
C, P, Z = ["S3_Ctrl_seed2026", "S3_Ctrl_seed2027"], ["S3_PBT_seed2026", "S3_PBT_seed2027"], "S3_PBT0_seed2026"
R = {a: rd(a) for a in C + P + [Z]}
mean = lambda arms, f: float(np.mean([f(R[a]) for a in arms]))
sa = lambda r: r["m"]["step_all"]; pm = lambda r: r["pm_u1_k1"]
pb1 = mean(P, sa) >= mean(C, sa) - 0.020
pb2 = mean(P, pm) - mean(C, pm) >= 0.020 and all(pm(R[a]) > mean(C, pm) for a in P)
pb3 = pm(R[P[0]]) - pm(R[Z]) >= 0.030
out = {"arms": R, "step_all_pbt_minus_ctrl": mean(P, sa) - mean(C, sa), "pm_k1_pbt_minus_ctrl": mean(P, pm) - mean(C, pm),
       "pm_k1_pbt_minus_pbt0": pm(R[P[0]]) - pm(R[Z]), "bars": {"PB-1": pb1, "PB-2": pb2, "PB-3": pb3}}
json.dump(out, open("docs/artifacts/wave_v3_pure_bt_verdict.json", "w"), indent=1)
for a, r in R.items():
  print(f"{a:18s} params {r['n_params']:>9,} step_op {r['m']['step_op']:.4f} step_ptr {r['m']['step_ptr']:.4f} step_all {r['m']['step_all']:.4f} ans {r['m']['ans']:.4f}"
        f" | P(M|U=1) k0 {r['pm_u1_k0']:.4f} k>=1 {r['pm_u1_k1']:.4f} | " + " ".join(f"{c} {r['census_u1'][c]:.3f}" for c in ("SOURCE", "ADDRESS", "SWAP", "FOCUS")))
print({k: round(v, 4) for k, v in out.items() if k not in ("arms", "bars")}, out["bars"])

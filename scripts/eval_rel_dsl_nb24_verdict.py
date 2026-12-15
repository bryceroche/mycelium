"""NB 20/24 extrapolation verdict (docs/V3_REL_DSL_NB24_PREREG.md §3): NOBIAS s0-s3."""
import json
import numpy as np
A = "docs/artifacts/rel_dsl_breaths_NOBIAS_NB{}_s{}.json"
B16 = json.load(open(A.format(16, "0123")))
B = {n: json.load(open(A.format(n, "0123"))) for n in (20, 24)}
K = {n: json.load(open(f"docs/artifacts/rel_dsl_stuck_NOBIAS_NB{n}.json")) for n in (16, 24)}
S = [f"s{s}" for s in range(4)]
g = all(abs(B[n][s][k] - B[n][s][k + "_shuf"]) <= 0.005 for n in (20, 24) for s in S for k in ("train", "deep"))
rx1 = all(B[20][s]["deep"] >= B16[s]["deep"] - 0.005 and B[24][s]["deep"] >= B[20][s]["deep"] - 0.005 and B[24][s]["train"] >= 0.98
          and K[24][f"sched_{s}_shallow"]["acc"] >= K[16][f"sched_{s}_shallow"]["acc"] - 0.005 for s in S)
m = float(np.mean([B[24][s]["deep"] for s in S]))
bars = {"GUARD": g, "RX-1": rx1, "RX-2": m >= 0.995}
for s in S:
  print(f"{s} DEEP 16 {B16[s]['deep']:.4f} 20 {B[20][s]['deep']:.4f} 24 {B[24][s]['deep']:.4f} | TRAIN24 {B[24][s]['train']:.3f} | SHALLOW 16 "
        f"{K[16][f'sched_{s}_shallow']['acc']:.4f} 24 {K[24][f'sched_{s}_shallow']['acc']:.4f} | RX-3 deep fails {K[24][f'sched_{s}_deep']['rx3']}")
print(f"mean DEEP@24 {m:.4f} ->", bars, "" if g else "  ** VOID **")
json.dump(dict(bars=bars, mean24=m), open("docs/artifacts/rel_dsl_nb24_verdict.json", "w"), indent=1)

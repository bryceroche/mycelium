"""16-breath readout verdict (docs/V3_REL_DSL_NB16_PREREG.md §4): NOBIAS seeds 2, 3 only."""
import json
import numpy as np
R = {s: json.load(open(f".cache/rel_dsl_PURE_NOBIAS_depth2c0.03125_s{s}.json")) for s in (2, 3)}
B = json.load(open("docs/artifacts/rel_dsl_breaths_NOBIAS_NB16_s23.json")); TGM = 0.9686
g = all(abs(B[f"s{s}"][n] - B[f"s{s}"][n + "_shuf"]) <= 0.005 for s in (2, 3) for n in ("train", "deep"))
d16 = [B[f"s{s}"]["deep"] for s in (2, 3)]; m = float(np.mean(d16))
bars = {"GUARD": g, "R16-1": all(B[f"s{s}"]["train"] >= 0.98 for s in (2, 3)), "R16-2": all(R[s]["deep"] >= 0.903 for s in (2, 3)),
        "R16-3": all(B[f"s{s}"]["deep"] >= R[s]["deep"] + 0.020 for s in (2, 3)), "R16-4": m >= TGM - 0.020, "R16-5": m >= TGM + 0.020}
for s in (2, 3): print(f"NOBIAS s{s} NB10 TRAIN {R[s]['train']:.3f} MID {R[s]['mid']:.3f} DEEP {R[s]['deep']:.4f} | NB16", B[f"s{s}"])
print(f"mean DEEP@16 {m:.4f} vs TGNOTEBOOK@16 {TGM} ->", bars, "" if g else "  ** VOID **")
json.dump(dict(bars=bars, nb16=B, nb10={s: R[s]["deep"] for s in (2, 3)}, mean16=m), open("docs/artifacts/rel_dsl_nb16_verdict.json", "w"), indent=1)

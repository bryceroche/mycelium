"""rel-DSL pure engine verdict (docs/V3_REL_DSL_PURE_PREREG.md §3)."""
import json
import numpy as np
L = lambda t: json.load(open(f".cache/rel_dsl_{t}.json"))
P0, P1, NP, PL = (L(t) for t in ("PURE_depth2c0.03125_s0", "PURE_depth2c0.03125_s1", "PURE_NOPRISM_depth2c0.03125_s0", "PURE_PLACEBO_depth2c0.03125_s0"))
NBK = [L(f"TGNOTEBOOK_depth2c0.03125_s{s}")["deep"] for s in (0, 1)]
TRIV = L("TGNOTEBOOK_depth2c0.03125_s0")["result"]["deep"]
pm = float(np.mean([P0["deep"], P1["deep"]])); d4 = P0["deep"] - NP["deep"]
bars = {"RP-1": P0["deep"] >= TRIV + 0.05 and P1["deep"] >= TRIV + 0.05, "RP-2": pm >= float(np.mean(NBK)) - 0.020,
        "RP-3": P0["deep"] - PL["deep"] >= 0.030, "RP-4": "HELPS" if d4 >= 0.020 else "HURTS" if d4 <= -0.020 else "EQUIVALENT"}
out = {"trivial_deep": TRIV, "notebook_deep": NBK, "pure_deep_mean": pm, "pure_minus_placebo": P0["deep"] - PL["deep"], "pure_minus_noprism": d4, "bars": bars,
       "arms": {r["tag"]: {k: r[k] for k in ("params", "train", "shallow", "mid", "deep", "deep_by_depth", "curve")} for r in (P0, P1, NP, PL)}}
json.dump(out, open("docs/artifacts/rel_dsl_pure_verdict.json", "w"), indent=1)
for r in (P0, P1, NP, PL): print(f"{r['tag']:34s} params {r['params']:>7,} TRAIN {r['train']:.3f} SHALLOW {r['shallow']:.3f} MID {r['mid']:.3f} DEEP {r['deep']:.3f} | " + " ".join(f"d{k} {v:.3f}" for k, v in r["deep_by_depth"].items()))
print(f"trivial {TRIV:.3f} | NOTEBOOK {NBK[0]:.4f}/{NBK[1]:.4f} |", {k: round(v, 4) for k, v in out.items() if isinstance(v, float)}, bars)

"""rel-DSL NOBIAS form verdict (docs/V3_REL_DSL_NOBIAS_PREREG.md §4). Reads the run JSONs, the shuffled-order audit, the INV+alt autopsy."""
import json
import numpy as np
J = lambda tag: json.load(open(f".cache/rel_dsl_PURE_{tag}.json"))
R = {s: J(f"NOBIAS_depth2c0.03125_s{s}") for s in (0, 1)}; E = {s: J(f"EDGE_depth2c0.03125_s{s}") for s in (0, 1)}
NBK = [json.load(open(f".cache/rel_dsl_TGNOTEBOOK_depth2c0.03125_s{s}.json"))["deep"] for s in (0, 1)]
AU = json.load(open("docs/artifacts/rel_dsl_factor_order_audit_NOBIAS.json")); IA = json.load(open("docs/artifacts/rel_dsl_invalt_NOBIAS.json"))
guard = all(abs(AU[f"NOBIAS_s{s}_{n}"]["ordered"] - AU[f"NOBIAS_s{s}_{n}"]["shuffled"]) <= 0.005 for s in (0, 1) for n in ("train", "deep"))
d = [R[s]["deep"] for s in (0, 1)]
bars = {"GUARD": guard, "RN-1": all(R[s]["train"] >= 0.98 for s in (0, 1)), "RN-2": all(R[s]["deep"] >= E[s]["deep"] + 0.020 for s in (0, 1)),
        "RN-3": all(IA[f"s{s}"]["rate"]["INV+alt"] <= 0.25 for s in (0, 1)), "RN-4": float(np.mean(d)) >= 0.9496}
arms = {v["tag"]: v for v in (R[0], R[1], E[0], E[1])}
json.dump(dict(notebook_deep=NBK, bars=bars, audit=AU, invalt=IA, arms={k: {f: v[f] for f in ("params", "train", "shallow", "mid", "deep", "deep_by_depth", "curve")}
          for k, v in arms.items()}), open("docs/artifacts/rel_dsl_nobias_verdict.json", "w"), indent=1)
for k, v in arms.items(): print(f"{k:32s} TRAIN {v['train']:.3f} SHALLOW {v['shallow']:.3f} MID {v['mid']:.3f} DEEP {v['deep']:.3f} | " + " ".join(f"d{a} {b:.3f}" for a, b in v["deep_by_depth"].items()))
print("INV+alt rate", {s: IA[s]["rate"] for s in IA}); print("audit", AU)
print(f"NOTEBOOK {NBK} ->", bars, "" if guard else "  ** VOID: order leak **")

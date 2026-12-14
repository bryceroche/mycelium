"""rel-DSL EDGE form verdict (docs/V3_REL_DSL_EDGE_PREREG.md §4). Reads the run JSONs (breath-9 readout = the committed plan)."""
import json
import numpy as np
J = lambda tag: json.load(open(f".cache/rel_dsl_PURE_{tag}.json"))
R = {s: J(f"EDGE_depth2c0.03125_s{s}") for s in (0, 1)}; W = {s: J(f"CONJ_depth2c0.03125_s{s}") for s in (0, 1)}
NW = J("WAVENW_depth2c0.03125_s0"); NBK = [json.load(open(f".cache/rel_dsl_TGNOTEBOOK_depth2c0.03125_s{s}.json"))["deep"] for s in (0, 1)]
d = [R[s]["deep"] for s in (0, 1)]
bars = {"RE-2": all(x >= NW["deep"] + 0.020 for x in d), "RE-3": all(R[s]["deep"] >= W[s]["deep"] + 0.020 for s in (0, 1)),
        "RE-1": all(R[s]["train"] >= 0.98 for s in (0, 1)), "RE-4": float(np.mean(d)) >= 0.9496}
arms = {v["tag"]: v for v in (R[0], R[1], W[0], W[1], NW)}
json.dump(dict(notebook_deep=NBK, bars=bars, arms={k: {f: v[f] for f in ("params", "train", "shallow", "mid", "deep", "deep_by_depth", "curve")}
          for k, v in arms.items()}), open("docs/artifacts/rel_dsl_edge_verdict.json", "w"), indent=1)
for k, v in arms.items(): print(f"{k:32s} TRAIN {v['train']:.3f} SHALLOW {v['shallow']:.3f} MID {v['mid']:.3f} DEEP {v['deep']:.3f} | " + " ".join(f"d{a} {b:.3f}" for a, b in v["deep_by_depth"].items()))
print(f"NOTEBOOK {NBK} ->", bars)

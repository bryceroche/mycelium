"""rel-DSL WAVE form verdict (docs/V3_REL_DSL_WAVE_PREREG.md §4). Reads the run JSONs (the breath-9 readout = the committed plan)."""
import json
import numpy as np
J = lambda tag: json.load(open(f".cache/rel_dsl_PURE_{tag}.json"))
R = {s: J(f"WAVE_depth2c0.03125_s{s}") for s in (0, 1)}; NW = J("WAVENW_depth2c0.03125_s0"); TRIV = 0.8552631578947368
NBK = [json.load(open(f".cache/rel_dsl_TGNOTEBOOK_depth2c0.03125_s{s}.json"))["deep"] for s in (0, 1)]
d = [R[s]["deep"] for s in (0, 1)]
bars = {"RW-0": abs(NW["deep"] - TRIV) <= 0.020, "RW-1": all(x >= NW["deep"] + 0.020 for x in d), "RW-2": all(x >= 0.875 for x in d),
        "RW-3": all(R[s]["train"] >= 0.957 for s in (0, 1)), "RW-4": float(np.mean(d)) >= 0.9496}
arms = {R[s]["tag"]: R[s] for s in (0, 1)}; arms[NW["tag"]] = NW
json.dump(dict(trivial_deep=TRIV, notebook_deep=NBK, bars=bars,
               arms={k: {f: v[f] for f in ("params", "train", "shallow", "mid", "deep", "deep_by_depth", "curve")} for k, v in arms.items()}),
          open("docs/artifacts/rel_dsl_wave_verdict.json", "w"), indent=1)
for k, v in arms.items(): print(f"{k:32s} TRAIN {v['train']:.3f} SHALLOW {v['shallow']:.3f} MID {v['mid']:.3f} DEEP {v['deep']:.3f} | " + " ".join(f"d{a} {b:.3f}" for a, b in v["deep_by_depth"].items()))
print(f"trivial {TRIV:.3f} NOTEBOOK {NBK} ->", bars)

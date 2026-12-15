"""Verdict for docs/V3_KEY_SCHEMES_PREREG.md."""
import json
R = json.load(open("docs/artifacts/key_schemes.json")); ref = {"random": (0.173, 0.063), "prime": (0.334, 0.178), "golden": (0.087, 0.015)}
kw = all(abs(R[f"N64_{s}"]["pairwise"][i] - ref[s][i]) <= 0.005 for s in ref for i in (0, 1))
c = {s: R[f"N64_{s}"]["capacity95"] for s in ref}
bars = {"KW": kw, "KB-1": c["golden"] >= 1.25 * c["random"], "KB-2": c["prime"] < c["random"]}
print("capacity95 @N64", c, "@N24", {s: R[f"N24_{s}"]["capacity95"] for s in ref}, "->", bars, "" if kw else "  ** VOID **")
json.dump(bars, open("docs/artifacts/key_schemes_verdict.json", "w"), indent=1)

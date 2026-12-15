"""Verdict for docs/V3_REL_DSL_WEAVE_PREREG.md."""
import json
def P(F, sc, nb): return json.load(open(f"docs/artifacts/rel_dsl_parity_{F}_{sc}_NB{nb}.json"))
BANK = {("EDGE", 0): 0.889, ("EDGE", 1): 0.878, ("NOBIAS", 0): 0.933, ("NOBIAS", 1): 0.918, ("NOBIAS", 2): 0.966, ("NOBIAS", 3): 0.944}
bars = {}
bars["PW"] = all(abs(P(F, "sync", 10)[f"s{s}_deep"]["acc"] - v) <= 0.001 + 0.0005 for (F, s), v in BANK.items())
bars["PA-1"] = all(P("EDGE", "rb", 20)[f"s{s}_deep"]["acc"] >= P("EDGE", "sync", 20)[f"s{s}_deep"]["acc"] + 0.020 for s in (0, 1))
for F, ss in (("EDGE", (0, 1)), ("NOBIAS", (0, 1, 2, 3))):
  for s in ss:
    print(F, f"s{s}", " ".join(f"{sc}@{nb} {P(F, sc, nb)[f's{s}_deep']['acc']:.4f}/train {P(F, sc, nb)[f's{s}_train']['acc']:.3f}/stuck {P(F, sc, nb)[f's{s}_deep']['stuck_by_breath'][-1]}"
                                   for sc in ("sync", "rb") for nb in (10, 20)))
R = json.load(open("docs/artifacts/rel_dsl_retraction.json")); W = R["witness"]
bars["RW"] = W["w1_miss"] == 0 and W["w2_miss"] == 0 and W["w3_miss"] == 0
bars["RT-2"] = R["deep"]["diag_unique_share"] >= 0.50
print("retraction", {k: R[k] for k in ("mid", "deep")}, "witness", W)
print("BARS", bars, "" if (bars["PW"] and bars["RW"]) else "  ** VOID **")
json.dump(bars, open("docs/artifacts/rel_dsl_weave_verdict.json", "w"), indent=1)

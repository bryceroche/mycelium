"""Verdict for docs/V3_REL_DSL_REDUNDANCY_PREREG.md (parts A and B)."""
import json, math
import numpy as np
C = json.load(open("docs/artifacts/rel_dsl_corruption.json")); W = C["witness"]; bars = {}
def sil(sp, k, a):
  v = C[sp]["table"][f"{k}/{a}"]; h = v["WIPEOUT"] + v["STALL"] + v["SILENT"]; return v["SILENT"] / h if h else 0.0
bars["WA"] = W["drop_wrong"] == 0 and W["core_miss"] == 0 and W["gold_ok"] == W["gold_n"]
bars["RA-1"] = all(sil("deep", k, "NONE") >= 0.50 for k in ("REWIRE", "OP"))
bars["RA-2"] = all(sil("deep", k, "CHECKSUM") <= 0.5 * sil("deep", k, "NONE") for k in ("REWIRE", "OP"))
bars["RA-3"] = all(sil("deep", k, "UNIT") <= 0.20 for k in ("REWIRE", "OP"))
bars["RA-4"] = C["deep"]["core_frac_mean"] is not None and C["deep"]["core_frac_mean"] <= 0.5
for sp in ("mid", "deep"):
  for k in ("DROP", "REWIRE", "OP"):
    print(sp, k, {a: round(sil(sp, k, a), 4) for a in ("NONE", "CHECKSUM", "UNIT")}, {a: C[sp]["table"][f"{k}/{a}"] for a in ("NONE", "CHECKSUM", "UNIT")})
  print(sp, "core/rel", C[sp]["core_frac_mean"], "n", C[sp]["n_cores"])
print("witness", W)
K = {S: json.load(open(f"docs/artifacts/rel_dsl_stuck_NOBIAS_NB{S}.json")) for S in (16, 24)}
F = {S: json.load(open(f"docs/artifacts/rel_dsl_fixedpoint_S{S}_NB40.json")) for S in (16, 24)}
wb = True
for S in (16, 24):
  for s in range(4):
    for sp in ("shallow", "deep"):
      ext = [sum(x["stuck"][b] for x in F[S][f"s{s}_{sp}"]) for b in range(S)]
      ref = K[S][f"sched_s{s}_{sp}"]["stuck_by_breath"]
      if ext != ref: wb = False; print("WB MISMATCH", S, s, sp, ext, ref)
bars["WB"] = wb
s3 = [x for x in F[16]["s3_shallow"] if x["stuck"][15] > 0 and x["stuck"][12] == x["stuck"][15]]
print("RB-1 s3 shallow items flat 13-16 under S16:", [(x["idx"], x["stuck"][12:16], "-> b40", x["stuck"][39], "ok", x["ok"]) for x in s3])
bars["RB-1(pred)"] = bool(s3) and all(x["stuck"][39] == 0 for x in s3)
ep = []
for S in (16, 24):
  b0 = math.ceil(2 * S / 3)
  for key, items in F[S].items():
    for x in items:
      st = x["stuck"]
      for b in range(max(b0, 3), 40):
        if st[b] > 0 and st[b - 3] == st[b]:
          ep.append((x["delta"][b], any(st[c] < st[b] for c in range(b + 1, 40)), S, key, x["idx"])); break
L = [d for d, l, *_ in ep if l]; N = [d for d, l, *_ in ep if not l]
print(f"RB-2 episodes: LATER {len(L)} STUCK40 {len(N)}; delta medians LATER {np.median(L) if L else None} STUCK40 {np.median(N) if N else None}")
if len(L) >= 5 and len(N) >= 5:
  auc = float(np.mean([(a > b) + 0.5 * (a == b) for a in L for b in N])); bars["RB-2"] = auc >= 0.90; print("RB-2 AUC", round(auc, 4))
else: bars["RB-2"] = "INSUFFICIENT"
for S in (16, 24):
  for key, items in F[S].items():
    for x in items:
      if x["stuck"][39] > 0:
        d = [v for v in x["delta"] if v is not None]
        print(f"RB-3 S{S} {key} item {x['idx']} d{x['depth']} stuck@40 {x['stuck'][39]} delta first {d[0]:.4g} b20 {x['delta'][20]} last {d[-1]:.4g}")
void = not (bars["WA"] and bars["WB"])
print("BARS", bars, "  ** VOID **" if void else "")
json.dump(dict(bars={k: (v if isinstance(v, str) else bool(v)) for k, v in bars.items()}, episodes=len(ep)), open("docs/artifacts/rel_dsl_redundancy_verdict.json", "w"), indent=1)

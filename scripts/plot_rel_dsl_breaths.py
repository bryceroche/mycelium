"""README figure: rel-DSL DEEP accuracy vs inference breaths (both engines trained at NB 10). Reads the banked artifacts
(docs/artifacts, untracked) and writes the tracked numbers + figure to docs/figures/rel_dsl_breaths.{json,svg}."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
A = "docs/artifacts/"
nb10 = {s: json.load(open(f".cache/rel_dsl_PURE_NOBIAS_depth2c0.03125_s{s}.json"))["deep"] for s in range(4)}
W = {10: [nb10[s] for s in range(4)]}
for n in (16, 20, 24):
  B = json.load(open(f"{A}rel_dsl_breaths_NOBIAS_NB{n}_s0123.json")); W[n] = [B[f"s{s}"]["deep"] for s in range(4)]
T = {}
for n in (10, 12, 14, 16, 20, 24):
  B = json.load(open(f"{A}rel_dsl_tgnotebook_audit_NB{n}.json")); T[n] = [B[f"s{s}"]["deep"] for s in range(2)]
out = dict(fixture="rel-DSL depth2 cov 0.03125: train depth <= 2 (47 items), DEEP = depth 5-9 (988 items)",
           wave_NOBIAS=dict(params=7681, seeds=[0, 1, 2, 3], deep=W), attention_TGNOTEBOOK=dict(params=742976, seeds=[0, 1], deep=T))
json.dump(out, open("docs/figures/rel_dsl_breaths.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
for D, lab, c, mk in ((W, "pure BT wave engine (NOBIAS), 7,681 params, 4 seeds", "#1f6f8b", "o"),
                      (T, "attention notebook (TGNOTEBOOK), 742,976 params, 2 seeds", "#c0504d", "s")):
  x = sorted(D); m = [np.mean(D[k]) for k in x]
  ax.plot(x, m, marker=mk, color=c, label=lab, lw=2)
  for k in x: ax.scatter([k] * len(D[k]), D[k], color=c, s=10, alpha=0.4)
ax.axvline(10, color="gray", ls=":", lw=1); ax.text(10.2, 0.997, "training budget", color="gray", fontsize=8)
ax.set_xlabel("breaths at inference (both trained at 10)"); ax.set_ylabel("DEEP accuracy (depth 5-9)")
ax.set_xticks([10, 12, 14, 16, 20, 24]); ax.set_ylim(0.90, 1.005); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
ax.set_title("rel-DSL: more breaths, the wave engine converges; attention drifts", fontsize=10)
fig.tight_layout(); fig.savefig("docs/figures/rel_dsl_breaths.svg"); print(json.dumps({k: np.round(np.mean(v), 4).item() for k, v in W.items()}), json.dumps({k: np.round(np.mean(v), 4).item() for k, v in T.items()}))

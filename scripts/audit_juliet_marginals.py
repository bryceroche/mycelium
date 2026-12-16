"""Bryce's 'MC pi estimate' (12-15), zero-GPU: count hits across MANY consistent states instead of taking the single best one. Per test
problem with Juliet label states: weight each state by exp(beta * sum_i cache log p_i(color_i)); each mention's round-1 marginal = the
weighted share of states giving it each class (the 'darts'). Compare per-mention cache argmax, the joint argmax (audit_joint_headroom),
and the marginal argmax at several beta, plus a product of the marginal with the per-mention cache (the two twins together).
beta is not tuned on test: all values are reported (descriptive)."""
import json
import numpy as np
D = np.load(".cache/prism_f1_data.npz"); SUB = D["SUB"]; C2 = int(D["C2"]); C1 = int(D["C1"])
per = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
cmap = {int(c, 16): k for k, c in enumerate(D["r2_colors"])}
CA = np.load(".cache/prism_f0e_cache.npy"); par = np.where(SUB.sum(0) > 0, SUB.argmax(0), -1)
te = np.nonzero(D["test"].astype(bool))[0]; BETAS = (0.1, 0.3, 1.0)
hit = {"pm": 0, "joint": 0, **{f"marg_{b}": 0 for b in BETAS}, **{f"prod_{b}": 0 for b in BETAS}}; n_m = 0
for i in te:
  if not per[int(i)]["juliet"]: continue
  z = np.load(f".cache/prism_f1_juliet/{int(i)}.npz"); n = z["sig_r2"].shape[1]
  if len(z["sig_r2"]) == 0: continue
  cls = np.vectorize(lambda c: cmap.get(int(c), C2))(z["sig_r2"]); y1 = D["r1"][i, :n]; lp = CA[i, :n]
  s = lp[np.arange(n)[None, :], cls].sum(-1); p1 = np.exp(lp) @ SUB.T; p1 = p1 / p1.sum(-1, keepdims=True)
  hit["pm"] += int((p1.argmax(-1) == y1).sum()); hit["joint"] += int((par[cls[s.argmax()]] == y1).sum())
  R = par[cls]                                                         # (S, n) round-1 class per state
  for b in BETAS:
    w = np.exp(b * (s - s.max())); w /= w.sum(); M = np.zeros((n, C1))
    for k in range(n): np.add.at(M[k], np.maximum(R[:, k], 0), w)
    hit[f"marg_{b}"] += int((M.argmax(-1) == y1).sum())
    hit[f"prod_{b}"] += int(((np.log(M + 1e-6) + np.log(p1 + 1e-12)).argmax(-1) == y1).sum())
  n_m += n
print(json.dumps({k: round(v / n_m, 4) for k, v in hit.items()} | {"mentions": n_m}))

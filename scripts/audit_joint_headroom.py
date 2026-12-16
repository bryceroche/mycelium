"""Headroom (zero-GPU): does JOINT decoding through Juliet's exact label states (every mention's role must belong to one consistent
expression over the givens) improve role accuracy over per-mention argmax of the counted cache? Test problems with Juliet label states.
Scoring per label state = sum_i cache log p_i(round-2 color of i in that state) (no pair term; NB-LOCAL's pair term reported too).
Round-1 accuracy of the argmax state's colors (via SUB) vs the cache's per-mention round-1 argmax on the SAME mentions; also the
ORACLE state (the label state with the most correct round-1 roles: the ceiling) and the GOLD-in-states rate.
Usage: python scripts/audit_joint_headroom.py"""
import json
import numpy as np
D = np.load(".cache/prism_f1_data.npz"); SUB = D["SUB"]; C2 = int(D["C2"])
per = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
cmap = {int(c, 16): k for k, c in enumerate(D["r2_colors"])}
CA = np.load(".cache/prism_f0e_cache.npy"); par = np.where(SUB.sum(0) > 0, SUB.argmax(0), -1)
te = np.nonzero(D["test"].astype(bool))[0]
pm, jt, orc, n_m, nprob = 0, 0, 0, 0, 0
for i in te:
  if not per[int(i)]["juliet"]: continue
  z = np.load(f".cache/prism_f1_juliet/{int(i)}.npz"); n = z["sig_r2"].shape[1]
  if len(z["sig_r2"]) == 0: continue
  cls = np.vectorize(lambda c: cmap.get(int(c), C2))(z["sig_r2"])          # (S, n)
  y1 = D["r1"][i, :n]; lp = CA[i, :n]
  s = lp[np.arange(n)[None, :], cls].sum(-1); best = cls[s.argmax()]
  r1_joint = par[best]; r1_pm = (np.exp(lp) @ SUB.T).argmax(-1)
  corr = (par[cls] == y1[None, :]).sum(-1)
  pm += int((r1_pm == y1).sum()); jt += int((r1_joint == y1).sum()); orc += int(corr.max()); n_m += n; nprob += 1
print(json.dumps(dict(problems=nprob, mentions=n_m, per_mention=round(pm / n_m, 4), joint_juliet=round(jt / n_m, 4), oracle_state=round(orc / n_m, 4))))

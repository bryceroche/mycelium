"""Headroom on the frozen-tile reader (zero-GPU, descriptive): Juliet joint / vote decoding and the answer read, using the Form 0f
reader's round-1 posteriors (phase seed 3; sklearn's optimum = the tinygrad fit per F0fW-A). A label state's score = sum_i log p_i(round-1
parent of its round-2 color). Compared with the NB cache's round-1 posteriors (direct round-1 NB) on the same mentions/problems.
ANS = the argmax state's value == gold (problems with Juliet states)."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f0f as F
from audit_context_headroom import feats, tr, te, rows, Ytr
from run_prism_nblocal import NB
from sklearn.linear_model import LogisticRegression
D = np.load(".cache/prism_f1_data.npz"); SUB = D["SUB"]; C2 = int(D["C2"]); C1 = int(D["C1"])
per = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
cmap = {int(c, 16): k for k, c in enumerate(D["r2_colors"])}; par = np.where(SUB.sum(0) > 0, SUB.argmax(0), -1)
Xtr, ytr, grp, Xte, yte = F.features(3, 1024)
lr = LogisticRegression(C=0.001, max_iter=1000).fit(Xtr, ytr)
PR = np.full((len(Xte), C1), 1e-9); PR[:, lr.classes_] = lr.predict_proba(Xte)
FB = {i: feats(i, "BASE") for i in tr + te}; nb = NB([x for i in tr for x in FB[i]], Ytr, C1)
PN = np.exp(np.stack([nb.logpost(x) for i in te for x in FB[i]]))
off = {}; k = 0
for i in te: off[i] = k; k += len(rows[i]["values"])
out = {}
for name, PP in (("reader", PR), ("nb", PN)):
  h = dict(pm=0, joint=0, vote=0, n=0, ans=0, nprob=0, orc=0)
  for i in te:
    if not per[int(i)]["juliet"]: continue
    z = np.load(f".cache/prism_f1_juliet/{int(i)}.npz"); n = z["sig_r2"].shape[1]
    if len(z["sig_r2"]) == 0: continue
    R = par[np.vectorize(lambda c: cmap.get(int(c), C2))(z["sig_r2"])]          # (S, n) round-1 per state
    p = PP[off[i]:off[i] + n]; lp = np.log(np.maximum(p, 1e-9)); y1 = D["r1"][i, :n]
    s = lp[np.arange(n)[None, :], np.maximum(R, 0)].sum(-1); best = s.argmax()
    w = np.exp(s - s.max()); w /= w.sum(); M = np.zeros((n, C1))
    for m in range(n): np.add.at(M[m], np.maximum(R[:, m], 0), w)
    h["pm"] += int((p.argmax(-1) == y1).sum()); h["joint"] += int((R[best] == y1).sum()); h["vote"] += int((M.argmax(-1) == y1).sum())
    h["orc"] += int((R == y1[None]).sum(-1).max()); h["n"] += n
    h["ans"] += int(str(z["values"][z["sig_value"][best]]) == rows[i]["gold"]); h["nprob"] += 1
  out[name] = dict(per_mention=round(h["pm"] / h["n"], 4), joint=round(h["joint"] / h["n"], 4), vote=round(h["vote"] / h["n"], 4),
                   oracle=round(h["orc"] / h["n"], 4), ANS=round(h["ans"] / h["nprob"], 4), problems=h["nprob"], mentions=h["n"])
print(json.dumps(out, indent=1)); json.dump(out, open("docs/artifacts/prism_f0f_juliet.json", "w"))

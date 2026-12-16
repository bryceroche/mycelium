"""Bryce's Slay-the-Spire gut (12-16), zero-GPU, descriptive: SYNERGY = a counted pairwise table over round-2 roles (the Tree as a
playbook). PMI(a, b) = log p(a, b in the same train problem) / (p(a) p(b)), counted from TRAIN gold round-2 colors (Laplace 1).
Juliet state score = sum_i log p_i(round-1 parent of color_i) [Form 0f reader, phase seed 3, sklearn optimum] + lam * sum_{i<j}
PMI(color_i, color_j). ANS + joint round 1 on the 585 test Juliet problems for lam in {0, 0.5, 1, 2} (all reported; none tuned).
Also SYN-ONLY (reader term dropped) and the same with the NB cache."""
import os, sys, json, warnings, itertools, collections
warnings.filterwarnings("ignore"); os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f0f as F
from audit_context_headroom import tr, te, rows
from sklearn.linear_model import LogisticRegression
D = np.load(".cache/prism_f1_data.npz"); SUB = D["SUB"]; C2 = int(D["C2"]); C1 = int(D["C1"]); K = C2 + 1
per = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
cmap = {int(c, 16): k for k, c in enumerate(D["r2_colors"])}; par = np.where(SUB.sum(0) > 0, SUB.argmax(0), 0)
single = np.ones(K); pair = np.ones((K, K)); npb = 0
for i in tr:
  cs = [int(c) for c in D["r2"][i][D["mmask"][i] > 0] if c >= 0]; npb += 1
  for c in set(cs): single[c] += 1
  for a, b in itertools.combinations(sorted(set(cs)), 2): pair[a, b] += 1; pair[b, a] += 1
ps = single / (npb + 2); pp = pair / (npb + 2); PMI0 = np.log(pp / (ps[:, None] * ps[None, :]))
KAPPA = float(os.environ.get("SYN_KAPPA", "0")); nab = pair - 1                    # observed co-occurrence counts
PMI = PMI0 * (nab / (nab + KAPPA)) if KAPPA > 0 else PMI0                         # shrink by evidence: n/(n+kappa) (the ledger's form)
Xtr, ytr, grp, Xte, yte = F.features(3, 1024)
lr = LogisticRegression(C=0.001, max_iter=1000).fit(Xtr, ytr); PR = np.full((len(Xte), C1), 1e-9); PR[:, lr.classes_] = lr.predict_proba(Xte)
off = {}; k = 0
for i in te: off[i] = k; k += len(rows[i]["values"])
LAMS = (0.0, 0.5, 1.0, 2.0); res = {}
acc = {l: dict(ans=0, joint=0) for l in LAMS}; acc["syn_only"] = dict(ans=0, joint=0); nm = nb = 0
for i in te:
  if not per[int(i)]["juliet"]: continue
  z = np.load(f".cache/prism_f1_juliet/{int(i)}.npz"); n = z["sig_r2"].shape[1]
  if len(z["sig_r2"]) == 0: continue
  cls = np.vectorize(lambda c: cmap.get(int(c), C2))(z["sig_r2"]); R = par[cls]; y1 = D["r1"][i, :n]; vals = z["values"][z["sig_value"]]
  lp = np.log(np.maximum(PR[off[i]:off[i] + n], 1e-9)); s_read = lp[np.arange(n)[None, :], R].sum(-1)
  s_syn = sum(PMI[cls[:, a], cls[:, b]] for a, b in itertools.combinations(range(n), 2)) if n > 1 else np.zeros(len(cls))
  for key, s in [(l, s_read + l * s_syn) for l in LAMS] + [("syn_only", s_syn + 1e-6 * s_read)]:
    bst = int(np.argmax(s)); acc[key]["ans"] += int(str(vals[bst]) == rows[i]["gold"]); acc[key]["joint"] += int((R[bst] == y1).sum())
  nm += n; nb += 1
out = {str(k): dict(ANS=round(v["ans"] / nb, 4), joint_r1=round(v["joint"] / nm, 4)) for k, v in acc.items()}; out["problems"] = nb
print(json.dumps(out, indent=1)); json.dump(out, open(f"docs/artifacts/prism_synergy{'_k' + str(int(KAPPA)) if KAPPA > 0 else ''}.json", "w"))

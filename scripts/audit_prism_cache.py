"""Bryce's gut 12-15: 'caching'. Zero-GPU, descriptive. The reader COMPUTES; NB-LOCAL is a CACHE (counted word->role statistics, the
Tree as a literal lookup, overfit by design). The census showed they fail on different mentions (reader wins rare round-1 classes, NB
wins class 51). Product of experts in round-1 space with NO weight tuned on test:
   log p(c) = log p_reader(c) + log p_nb(c) - log p_train(c)          (the prior counted once)
Also reported: a 2-fold CV weight over test problems (w chosen on the other fold), for information only.
Usage: python scripts/audit_prism_cache.py TAG [TAG ...]"""
import os, sys, json, collections
os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
from audit_text_pairs import toks_of, sentences_end
from run_prism_nblocal import mention_feats, NB
rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]; D = np.load(".cache/prism_f1_data.npz"); C1 = int(D["C1"]); SUB = D["SUB"]
tr = [i for i in range(len(rows)) if not D["test"][i]]; te = [i for i in range(len(rows)) if D["test"][i]]
MF = {i: [mention_feats(r, toks_of(r["text"]), m, sentences_end(r["text"])) for m in range(len(r["values"]))] for i, r in enumerate(rows)}
Ytr = [int(D["r1"][i, m]) for i in tr for m in range(len(rows[i]["values"]))]
nb = NB([MF[i][m] for i in tr for m in range(len(rows[i]["values"]))], Ytr, C1)
lpr = np.log(np.bincount(Ytr, minlength=C1) + 1.0); lpr -= np.log(np.exp(lpr).sum())
TE = [(j, i, m) for j, i in enumerate(te) for m in range(len(rows[i]["values"]))]
Y = np.array([int(D["r1"][i, m]) for _, i, m in TE]); G = np.array([j % 2 for j, _, _ in TE])
LN = np.stack([np.maximum(nb.logpost(MF[i][m]), -50) for _, i, m in TE])
out = dict(nb=round(float((LN.argmax(1) == Y).mean()), 4))
big = collections.Counter(Ytr).most_common(1)[0][0]
for tag in sys.argv[1:]:
  R = np.load(f".cache/{tag}_R2.npy").astype(np.float32)
  LR = []
  for j, _, m in TE:
    x = R[j, m] - R[j, m].max(); p1 = np.exp(x) @ SUB.T; p1 = p1 / p1.sum(); LR.append(np.log(np.maximum(p1, 1e-12)))
  LR = np.array(LR)
  poe = (LR + LN - lpr).argmax(1)
  cv = np.zeros_like(Y)
  for f in (0, 1):
    a, b = G != f, G == f
    w = max((0.25, 0.5, 1.0, 2.0, 4.0), key=lambda w: ((LR[a] + w * (LN[a] - lpr)).argmax(1) == Y[a]).mean())
    cv[b] = (LR[b] + w * (LN[b] - lpr)).argmax(1)
  out[tag] = dict(reader=round(float((LR.argmax(1) == Y).mean()), 4), cache_poe=round(float((poe == Y).mean()), 4),
                  cache_cv=round(float((cv == Y).mean()), 4), poe_big=round(float((poe == Y)[Y == big].mean()), 3),
                  poe_rare=round(float((poe == Y)[Y != big].mean()), 3), nb_rare=round(float((LN.argmax(1) == Y)[Y != big].mean()), 3),
                  reader_rare=round(float((LR.argmax(1) == Y)[Y != big].mean()), 3))
print(json.dumps(out, indent=1)); json.dump(out, open("docs/artifacts/prism_cache.json", "w"))

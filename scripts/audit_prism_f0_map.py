"""Bryce's gut 12-15: 'I know how to navigate to her house but I don't know the name of the street.' Zero-GPU, descriptive.
Does the reader's own state space already separate the round-1 classes (the MAP) even where its frozen-code readout fails to NAME
them? Proxy state = the saved EMA test logits (a fixed linear image of z). 2-fold cross-validation over test PROBLEMS: fit round-1
class centroids (mean of row-centered logits) on one fold, classify the other by nearest centroid (cosine) with the train
log-prior; compare with the readout's own round-1 argmax on the same mentions.
Usage: python scripts/audit_prism_f0_map.py TAG [TAG ...]"""
import sys, json, collections
import numpy as np
D = np.load(".cache/prism_f1_data.npz"); SUB = D["SUB"]; C1 = int(D["C1"])
te = np.nonzero(D["test"].astype(bool))[0]; tr = np.nonzero(~D["test"].astype(bool))[0]
ytr = D["r1"][tr][D["mmask"][tr] > 0]; lp = np.log(np.bincount(ytr, minlength=C1) + 1.0); lp -= np.log(np.exp(lp).sum())
for tag in sys.argv[1:]:
  R = np.load(f".cache/{tag}_R2.npy").astype(np.float32)
  X, Y, G, OWN = [], [], [], []
  for j, i in enumerate(te):
    for m in range(int(D["mmask"][i].sum())):
      x = R[j, m] - R[j, m].mean(); X.append(x / (np.linalg.norm(x) + 1e-9)); Y.append(int(D["r1"][i, m])); G.append(j % 2)
      OWN.append(int((np.exp(R[j, m] - R[j, m].max()) @ SUB.T).argmax()))
  X, Y, G, OWN = map(np.array, (X, Y, G, OWN)); pred = np.zeros_like(Y)
  for f in (0, 1):
    a, b = G != f, G == f; cls = np.unique(Y[a])
    Cn = np.stack([X[a][Y[a] == c].mean(0) for c in cls]); Cn /= np.linalg.norm(Cn, axis=1, keepdims=True) + 1e-9
    best = None
    for k in (5.0, 10.0, 20.0, 40.0):                     # temperature chosen on the FIT fold only
      s = k * X[a] @ Cn.T + lp[cls]; acc = (cls[s.argmax(1)] == Y[a]).mean()
      if best is None or acc > best[0]: best = (acc, k)
    pred[b] = cls[(best[1] * X[b] @ Cn.T + lp[cls]).argmax(1)]
  big = collections.Counter(ytr.tolist()).most_common(1)[0][0]
  print(json.dumps(dict(tag=tag, own_readout=round(float((OWN == Y).mean()), 4), map_centroid_cv=round(float((pred == Y).mean()), 4),
        own_big=round(float((OWN == Y)[Y == big].mean()), 3), map_big=round(float((pred == Y)[Y == big].mean()), 3), nb_anchor=0.4374)))

"""Form 0e cache (docs/V3_PRISM_FORM0E_PREREG.md): the Tree as a literal lookup. NB-LOCAL's round-2 count statistics (the same
features as scripts/run_prism_nblocal.py: window words, q flag, decade, exact value; Laplace 1) -> per-mention round-2 log posteriors.
TEST mentions: counts over all train problems. TRAIN mentions: LEAVE-ONE-PROBLEM-OUT counts (the problem's own features, labels and
class counts subtracted), so the cache is never shown its own answer. Floor -30. Writes .cache/prism_f0e_cache.npy (n, MMAX, C2+1) f32.
Witness (--check): 5 random train problems recomputed from scratch with that problem removed (max |diff|), and the test cache equals
run_prism_nblocal's nb2 logpost (max |diff|)."""
import os, sys, json, collections
os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
from audit_text_pairs import toks_of, sentences_end
from run_prism_nblocal import mention_feats, NB
rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]; D = np.load(".cache/prism_f1_data.npz")
C = int(D["C2"]) + 1; MMAX = D["mmask"].shape[1]; FLOOR = -30.0
tr = [i for i in range(len(rows)) if not D["test"][i]]; te = [i for i in range(len(rows)) if D["test"][i]]
MF = {i: [mention_feats(r, toks_of(r["text"]), m, sentences_end(r["text"])) for m in range(len(r["values"]))] for i, r in enumerate(rows)}
Y = {i: [int(D["r2"][i, m]) for m in range(len(rows[i]["values"]))] for i in range(len(rows))}
feat = sorted({k for i in tr for x in MF[i] for k in x}); fid = {k: j for j, k in enumerate(feat)}; V = len(feat)
cnt = np.zeros((V, C)); ncls = np.zeros(C)
def add(i, s):
  for x, y in zip(MF[i], Y[i]):
    if y < 0: continue
    ncls[y] += s
    for k, n in x.items(): cnt[fid[k], y] += s * n
for i in tr: add(i, 1)
def logpost(x, cnt, ncls, V):
  tot = cnt.sum(0); seen = ncls > 0; s = np.full(C, -1e9)
  s[seen] = np.log(ncls[seen] / ncls.sum())
  for k, n in x.items():
    if k in fid: s[seen] += n * np.log((cnt[fid[k], seen] + 1) / (tot[seen] + V))
  m = s.max(); s = s - (m + np.log(np.exp(s - m).sum())); return np.maximum(s, FLOOR)
OUT = np.zeros((len(rows), MMAX, C), np.float32)
for i in te:
  for m, x in enumerate(MF[i]): OUT[i, m] = logpost(x, cnt, ncls, V)
for i in tr:
  add(i, -1)
  Vi = int(((cnt > 0).any(1)).sum())                       # vocabulary without this problem (the from-scratch NB's V)
  for m, x in enumerate(MF[i]): OUT[i, m] = logpost({k: n for k, n in x.items() if cnt[fid[k]].sum() > 0}, cnt, ncls, Vi)
  add(i, 1)
np.save(".cache/prism_f0e_cache.npy", OUT)
if "--check" in sys.argv:
  rng = np.random.default_rng(0); res = {}
  errs = []
  for i in rng.choice(tr, 5, replace=False):
    others = [j for j in tr if j != i]
    nb = NB([MF[j][m] for j in others for m in range(len(MF[j])) if Y[j][m] >= 0], [Y[j][m] for j in others for m in range(len(MF[j])) if Y[j][m] >= 0], C)
    for m, x in enumerate(MF[i]): errs.append(float(np.abs(np.maximum(nb.logpost(x), FLOOR) - OUT[i, m]).max()))
  res["loo_max_diff"] = max(errs)
  nb = NB([MF[j][m] for j in tr for m in range(len(MF[j])) if Y[j][m] >= 0], [Y[j][m] for j in tr for m in range(len(MF[j])) if Y[j][m] >= 0], C)
  res["test_max_diff"] = max(float(np.abs(np.maximum(nb.logpost(x), FLOOR) - OUT[i, m]).max()) for i in te[:60] for m, x in enumerate(MF[i]))
  SUB = D["SUB"]; ok = []; ok2 = []
  for i in te:
    for m in range(len(MF[i])):
      p = np.exp(OUT[i, m]); ok.append(int((p @ SUB.T).argmax() == D["r1"][i, m])); ok2.append(int(OUT[i, m].argmax() == D["r2"][i, m]))
  res["cache_only_r1_subtree"] = round(float(np.mean(ok)), 4); res["cache_only_r2"] = round(float(np.mean(ok2)), 4)
  res["PASS"] = res["loo_max_diff"] < 1e-6 and res["test_max_diff"] < 1e-6
  print(json.dumps(res)); json.dump(res, open("docs/artifacts/prism_f0e_cache_witness.json", "w"))

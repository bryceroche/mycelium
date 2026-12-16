"""Form 0c error census (zero-GPU, descriptive; docs/V3_PRISM_FORM0C_PREREG.md "What follows").
(1) Where does NB-LOCAL's round-1 lead come from? NB direct round 1 with feature subsets: ALL / WORDS (window words only) / NUM
    (val + decade + question flag only).
(2) The filler hypothesis (relay 12-15): word salience s_w = information gain of word w about the round-1 class (train counts).
    cue share of a mention = (top-2 window saliences) / (sum of window saliences). Test mentions split into cue-share tertiles;
    reader accuracy and NB accuracy are reported per tertile (the reader read from saved EMA test logits .cache/<TAG>_R2.npy).
    Filler hypothesis predicts: reader - NB is most negative in the LOW-cue-share tertile.
(3) Per-class: round-1 accuracy of the reader vs NB on the 8 most frequent test classes.
Usage: python scripts/audit_prism_f0_census.py [TAG ...]"""
import os, sys, json, math, collections
os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
from audit_text_pairs import toks_of, sentences_end
from run_prism_nblocal import mention_feats, NB

rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]; D = np.load(".cache/prism_f1_data.npz")
C1 = int(D["C1"]); SUB = D["SUB"]
tr = [i for i in range(len(rows)) if not D["test"][i]]; te = [i for i in range(len(rows)) if D["test"][i]]
MF = {}
for i, r in enumerate(rows):
  toks = toks_of(r["text"]); last = sentences_end(r["text"]); MF[i] = [mention_feats(r, toks, m, last) for m in range(len(r["values"]))]
sub = lambda x, keep: collections.Counter({k: v for k, v in x.items() if keep(k)})
SETS = dict(ALL=lambda k: True, WORDS=lambda k: k.startswith("w:"), NUM=lambda k: not k.startswith("w:"))
Ytr = [int(D["r1"][i, m]) for i in tr for m in range(len(rows[i]["values"]))]
TE = [(j, i, m) for j, i in enumerate(te) for m in range(len(rows[i]["values"]))]
Yte = np.array([int(D["r1"][i, m]) for _, i, m in TE])
out = {"n_test_mentions": len(TE)}; nbok = {}
for name, keep in SETS.items():
  nb = NB([sub(MF[i][m], keep) for i in tr for m in range(len(rows[i]["values"]))], Ytr, C1)
  pred = np.array([nb.logpost(sub(MF[i][m], keep)).argmax() for _, i, m in TE]); nbok[name] = pred == Yte
  out[f"nb_r1_{name}"] = round(float(nbok[name].mean()), 4)
# salience: information gain of each word about round 1
cnt = collections.defaultdict(collections.Counter); prior = collections.Counter(Ytr)
for i in tr:
  for m in range(len(rows[i]["values"])):
    for k in MF[i][m]:
      if k.startswith("w:"): cnt[k][int(D["r1"][i, m])] += 1
N = len(Ytr); pc = {c: prior[c] / N for c in prior}
sal = {}
for k, cc in cnt.items():
  n = sum(cc.values()); sal[k] = sum((v / n) * math.log((v / n) / pc[c]) for c, v in cc.items()) * (n / (n + 5))   # shrunk toward 0
def share(x):
  s = sorted((sal.get(k, 0.0) for k in x if k.startswith("w:")), reverse=True)
  return sum(s[:2]) / sum(s) if sum(s) > 0 else 1.0
cs = np.array([share(MF[i][m]) for _, i, m in TE]); q = np.quantile(cs, [1 / 3, 2 / 3]); tert = np.digitize(cs, q)
out["cue_share_tertile_edges"] = [round(float(v), 3) for v in q]
out["nb_by_tertile"] = [round(float(nbok["ALL"][tert == t].mean()), 4) for t in range(3)]
top = [c for c, _ in collections.Counter(Yte.tolist()).most_common(8)]
out["top_classes"] = {str(c): dict(n=int((Yte == c).sum()), nb=round(float(nbok["ALL"][Yte == c].mean()), 3)) for c in top}
for tag in sys.argv[1:]:
  R = np.load(f".cache/{tag}_R2.npy").astype(np.float32)          # (n_test, M, C2+1)
  pr = np.array([(np.exp(R[j, m] - R[j, m].max()) @ SUB.T).argmax() for j, _, m in TE]); ok = pr == Yte
  t = dict(r1=round(float(ok.mean()), 4), by_tertile=[round(float(ok[tert == k].mean()), 4) for k in range(3)])
  t["minus_nb_by_tertile"] = [round(a - b, 4) for a, b in zip(t["by_tertile"], out["nb_by_tertile"])]
  t["top_classes"] = {str(c): round(float(ok[Yte == c].mean()), 3) for c in top}
  t["pred_majority_share"] = round(float((pr == collections.Counter(Ytr).most_common(1)[0][0]).mean()), 3)
  out[tag] = t
print(json.dumps(out, indent=1))
json.dump(out, open("docs/artifacts/prism_f0_census.json", "w"))

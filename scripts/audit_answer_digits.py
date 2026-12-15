"""Zero-GPU, descriptive (no bars): Bryce's per-breath answer-digit gut (12-15). Breath k graded on the answer's decade + first k
significant digits (925,798,264 -> 9e8, 9.3e8, 9.26e8 ...).
(1) Headroom: if the first k digits were known exactly, how many of Juliet's candidates (prism_f1_juliet, test, gold in A) survive?
(2) Free lunch: how predictable are the decade / decade + leading digit from surface statistics (NB on question words + the
givens' digit lengths) vs the train-majority constant?
Usage: python scripts/audit_answer_digits.py"""
import json, math, collections
import numpy as np

rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]
per = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
sig = lambda v, k: (len(str(v)), str(v)[:k])
res = collections.defaultdict(list); uniq = collections.Counter(); n = 0
for i, r in enumerate(rows):
  if not r["test"] or not per[i]["juliet"]: continue
  A = [int(v) for v in np.load(f".cache/prism_f1_juliet/{i}.npz")["values"]]; g = int(r["gold"])
  if g not in A: continue
  n += 1; res["all"].append(len(A))
  S = [v for v in A if len(str(v)) == len(str(g))]; res["dec"].append(len(S)); uniq["dec"] += len(S) == 1
  for k in (1, 2, 3):
    S = [v for v in A if sig(v, k) == sig(g, k)]; res[k].append(len(S)); uniq[k] += len(S) == 1
print("test problems with gold in A:", n)
for k in ("all", "dec", 1, 2, 3):
  a = np.array(res[k]); print(k, "median", np.median(a), "bits", round(float(np.median(np.log2(a))), 2), "unique", round(uniq[k] / n, 3) if k != "all" else "")


def f(r):
  c = collections.Counter("w:" + t for t in r["toks"][r["q_tok"]:] if t.isalpha())
  for v in r["values"]: c["dv:" + str(len(v))] += 1
  c["maxd:" + str(max(len(v) for v in r["values"]))] = 1; c["n:" + str(len(r["values"]))] = 1
  return c


tr = [r for r in rows if not r["test"]]; te = [r for r in rows if r["test"]]
for name, L in (("decade", lambda r: len(r["gold"])), ("decade+lead", lambda r: (len(r["gold"]), r["gold"][0]))):
  cls = collections.Counter(L(r) for r in tr); cnt = collections.defaultdict(collections.Counter); V = set()
  for r in tr:
    for k, m in f(r).items(): cnt[L(r)][k] += m; V.add(k)
  tot = {c: sum(cnt[c].values()) for c in cls}
  pred = lambda r: max(cls, key=lambda c: math.log(cls[c] / len(tr)) + sum(m * math.log((cnt[c][k] + 1) / (tot[c] + len(V))) for k, m in f(r).items() if k in V))
  maj = cls.most_common(1)[0][0]
  print(name, "majority", round(float(np.mean([L(r) == maj for r in te])), 3), "NB", round(float(np.mean([pred(r) == L(r) for r in te])), 3))

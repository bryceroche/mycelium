"""Zero-GPU PAIR PROBE (docs/V3_TEXT_PAIRS_PREREG.md): can zero-weight statistics over the text read WHICH numerals combine (share a
gold rel factor)? Unit: a pair of GIVEN vars of one GSM8K gold graph, both with mention spans. Label: they occur in a common rel factor.
Split by problem: sha1(pkey) % 5 == 0 -> test. Features (no learned weights): dist:k = floor(log2(1 + token distance between the
nearest mentions)); same_sent; words strictly between the nearest mentions ('b:' + word, at most 12 words, else 'b:LONG' bucket);
decade pair 'dd:i_j' (ordered by text position); question flags. Predictors: BASE (prevalence), DIST (NB on dist + same_sent only),
NB (all features). Metric: test AUC of the NB log-odds; plus per-problem exact recovery (every pair of the problem classified right at
threshold 0.5 posterior) for NB and for DIST.
Usage: python scripts/audit_text_pairs.py -> docs/artifacts/text_pairs.json"""
import re, sys, json, math, hashlib, itertools, collections
import numpy as np
sys.path.insert(0, "scripts")
from audit_text_wl import sentences_end


def toks_of(text): return [(m.start(), m.end(), m.group().lower()) for m in re.finditer(r"[A-Za-z]+|\d[\d,./]*", text)]


def tok_idx(toks, spans):
  return [i for a, b in spans for i, (s, e, _) in enumerate(toks) if s < b and e > a]


def sent_id(text, pos): return len(re.findall(r"[.?!](\s|$)", text[:pos]))


def decade(v):
  v = float(v)
  return str(int(math.floor(math.log10(abs(v))))) if v and v.is_integer() else ("frac" if v else "zero")


def pair_feats(text, toks, ia, ib, va, vb, last):
  best = min(((abs(x - y), x, y) for x in ia for y in ib), default=None)
  if best is None: return None
  d, x, y = best; lo, hi = sorted((x, y)); f = collections.Counter()
  f["dist:" + str(int(math.log2(1 + d)))] = 1
  f["same_sent:" + str(int(sent_id(text, toks[x][0]) == sent_id(text, toks[y][0])))] = 1
  between = [toks[i][2] for i in range(lo + 1, hi) if toks[i][2].isalpha()]
  if len(between) > 12: f["b:LONG"] = 1
  else:
    for w in between: f["b:" + w] += 1
  first, second = (va, vb) if x <= y else (vb, va)
  f["dd:" + decade(first) + "_" + decade(second)] = 1
  f["q:" + str(int(toks[max(x, y)][0] >= last))] = 1
  return f


def load():
  mix = open(".cache/form_mix_pm35c.jsonl").readlines(); seen = set(); data = []
  for l in open(".cache/rel_dsl_rows.jsonl"):
    t = json.loads(l)
    if t["split"] != "train" or not str(t.get("pkey", "")).startswith("gsm8k:") or t["pkey"] in seen: continue
    seen.add(t["pkey"]); r = json.loads(mix[t["row"]]); m = r.get("mentions") or {}; toks = toks_of(r["text"]); last = sentences_end(r["text"])
    test = int(hashlib.sha1(t["pkey"].encode()).hexdigest(), 16) % 5 == 0
    gv = {f["var"]: f["value"] for f in t["facs"] if f["ftype"] == "given" and m.get(str(f["var"]))}
    co = set()
    for f in t["facs"]:
      if f["ftype"] == "rel": co |= set(itertools.combinations(sorted(set(f["args"]) | {f["result"]}), 2))
    for a, b in itertools.combinations(sorted(gv), 2):
      x = pair_feats(r["text"], toks, tok_idx(toks, m[str(a)]), tok_idx(toks, m[str(b)]), gv[a], gv[b], last)
      if x is not None: data.append(dict(pkey=t["pkey"], test=test, x=x, y=int((a, b) in co)))
  return data


def nb(train, keep):
  cnt = {0: collections.Counter(), 1: collections.Counter()}; n = collections.Counter(d["y"] for d in train); V = set()
  for d in train:
    for k, c in d["x"].items():
      if keep(k): cnt[d["y"]][k] += c; V.add(k)
  tot = {y: sum(cnt[y].values()) for y in (0, 1)}
  def logodds(x):
    s = math.log(n[1] / n[0])
    for k, c in x.items():
      if keep(k) and k in V: s += c * (math.log((cnt[1][k] + 1) / (tot[1] + len(V))) - math.log((cnt[0][k] + 1) / (tot[0] + len(V))))
    return s
  return logodds


def auc(s, y):
  s, y = np.asarray(s), np.asarray(y); o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
  P = y.sum(); N = len(y) - P; return float((r[y == 1].sum() - P * (P + 1) / 2) / (P * N))


def main():
  data = load(); tr = [d for d in data if not d["test"]]; te = [d for d in data if d["test"]]
  wit = dict(disjoint=not ({d["pkey"] for d in tr} & {d["pkey"] for d in te}), n_train=len(tr), n_test=len(te),
             prev_train=round(float(np.mean([d["y"] for d in tr])), 4), prev_test=round(float(np.mean([d["y"] for d in te])), 4))
  print("WITNESS", wit); out = dict(witness=wit)
  yte = [d["y"] for d in te]
  for nm, keep in (("DIST", lambda k: k.startswith(("dist:", "same_sent:"))), ("NB", lambda k: True)):
    lo = nb(tr, keep); s = [lo(d["x"]) for d in te]
    byp = collections.defaultdict(list)
    for d, v in zip(te, s): byp[d["pkey"]].append((v > 0) == bool(d["y"]))
    out[nm] = dict(auc=round(auc(s, yte), 4), acc=round(float(np.mean([(v > 0) == bool(y) for v, y in zip(s, yte)])), 4),
                   problem_exact=round(float(np.mean([all(v) for v in byp.values()])), 4), n_problems=len(byp))
    print(nm, out[nm])
  out["BASE"] = dict(acc=round(1 - wit["prev_test"], 4), auc=0.5); print("BASE", out["BASE"])
  json.dump(out, open("docs/artifacts/text_pairs.json", "w"), indent=1)


if __name__ == "__main__":
  main()

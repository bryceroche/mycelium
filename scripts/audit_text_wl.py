"""Zero-GPU TEXT -> WL-COLOR PROBE (docs/V3_TEXT_WL_PREREG.md): how much of the pure-math tree's coarse levels can zero-weight
statistics over the WORDS around a numeral read? Unit: a GIVEN var of a GSM8K gold graph with numeral mention spans (row 'mentions').
Targets: the var's WL color at round 1 and round 2 (scripts/census_wl_trees.py). Split by PROBLEM: sha1(pkey) % 5 == 0 -> test.
Features (no learned weights, no embedding): lowercase alphabetic words within +-6 word tokens of every mention of the var (the
numeral itself excluded), 'dec:k' = floor(log10 |value|) of the given (the log-10 clock; 'dec:frac' for non-integers), 'q:1' if a
mention sits in the last sentence. Vocabulary from TRAIN problems only.
Predictors: MAJ (train majority); NB (multinomial counts, Laplace 1: sufficient statistics); WC (Welford centroid: per-color running
mean of L2-normalized feature vectors, predict max cosine); MAG (NB on dec + q only: no words); SHUF (NB on train labels permuted);
BIRCH (sklearn Birch, n_clusters=None, thresholds 0.5 / 0.7 / 0.9 on L2-normalized vectors; unsupervised; NMI with the color on test
and cluster-majority accuracy).
Usage: WITNESS_ONLY=1 python scripts/audit_text_wl.py ; python scripts/audit_text_wl.py -> docs/artifacts/text_wl.json"""
import os, re, sys, json, math, hashlib, collections
import numpy as np
sys.path.insert(0, "scripts")
import census_wl_trees as W

WIN = 6


def sentences_end(text):
  ends = [m.end() for m in re.finditer(r"[.?!](\s|$)", text)]
  return ends[-2] if len(ends) >= 2 else 0                       # start of the last sentence


def feats(text, spans, value, last_start):
  toks = [(m.start(), m.end(), m.group().lower()) for m in re.finditer(r"[A-Za-z]+|\d[\d,./]*", text)]
  out = collections.Counter()
  for a, b in spans:
    idx = [i for i, (s, e, _) in enumerate(toks) if s < b and e > a]
    if not idx: continue
    lo, hi = max(0, idx[0] - WIN), min(len(toks), idx[-1] + 1 + WIN)
    for i in range(lo, hi):
      if i in idx: continue
      w = toks[i][2]
      if w.isalpha(): out["w:" + w] += 1
    if a >= last_start: out["q:1"] = 1
  v = float(value) if not isinstance(value, str) else float(eval(value))
  out["dec:" + (str(int(math.floor(math.log10(abs(v))))) if v and float(v).is_integer() else ("frac" if v else "zero"))] = 1
  return out


def load():
  mix = open(".cache/form_mix_pm35c.jsonl").readlines(); seen = set(); data = []
  for l in open(".cache/rel_dsl_rows.jsonl"):
    t = json.loads(l)
    if t["split"] != "train" or not str(t.get("pkey", "")).startswith("gsm8k:") or t["pkey"] in seen: continue
    seen.add(t["pkey"]); r = json.loads(mix[t["row"]]); hist = W.wl(t); ls = sentences_end(r["text"])
    test = int(hashlib.sha1(t["pkey"].encode()).hexdigest(), 16) % 5 == 0
    for f in t["facs"]:
      if f["ftype"] != "given": continue
      sp = (r.get("mentions") or {}).get(str(f["var"]))
      if not sp: continue
      data.append(dict(pkey=t["pkey"], test=test, x=feats(r["text"], sp, f["value"], ls), r1=hist[1][("v", f["var"])], r2=hist[2][("v", f["var"])]))
  return data


def nb_fit(X, y, keep=None):
  cls = collections.Counter(y); cnt = collections.defaultdict(collections.Counter); vocab = set()
  for x, c in zip(X, y):
    for k, n in x.items():
      if keep and not keep(k): continue
      cnt[c][k] += n; vocab.add(k)
  tot = {c: sum(cnt[c].values()) for c in cls}; V = len(vocab); N = len(y)
  def pred(x):
    best, bs = None, -1e18
    for c in cls:
      s = math.log(cls[c] / N) + sum(n * math.log((cnt[c][k] + 1) / (tot[c] + V)) for k, n in x.items() if k in vocab and (not keep or keep(k)))
      if s > bs: best, bs = c, s
    return best
  return pred, vocab


def vec(x, vi):
  v = np.zeros(len(vi), np.float32)
  for k, n in x.items():
    if k in vi: v[vi[k]] += n
  nr = np.linalg.norm(v); return v / nr if nr else v


def main():
  data = load(); tr = [d for d in data if not d["test"]]; te = [d for d in data if d["test"]]
  ptr, pte = {d["pkey"] for d in tr}, {d["pkey"] for d in te}
  wit = dict(disjoint=not (ptr & pte), n_train=len(tr), n_test=len(te), p_train=len(ptr), p_test=len(pte))
  print("WITNESS", wit)
  if os.environ.get("WITNESS_ONLY") == "1": return
  out = dict(witness=wit)
  rng = np.random.default_rng(20261215)
  for lvl in ("r1", "r2"):
    ytr = [d[lvl] for d in tr]; yte = [d[lvl] for d in te]; acc = lambda p: round(float(np.mean([p(d["x"]) == y for d, y in zip(te, yte)])), 4)
    maj = collections.Counter(ytr).most_common(1)[0][0]; R = dict(MAJ=round(float(np.mean([y == maj for y in yte])), 4))
    nb, vocab = nb_fit([d["x"] for d in tr], ytr); R["NB"] = acc(nb)
    mag, _ = nb_fit([d["x"] for d in tr], ytr, keep=lambda k: k.startswith(("dec:", "q:"))); R["MAG"] = acc(mag)
    sh = list(ytr); rng.shuffle(sh); shp, _ = nb_fit([d["x"] for d in tr], sh); R["SHUF"] = acc(shp)
    vi = {k: i for i, k in enumerate(sorted(vocab))}; Xtr = np.stack([vec(d["x"], vi) for d in tr]); Xte = np.stack([vec(d["x"], vi) for d in te])
    cls = sorted(set(ytr)); C = np.zeros((len(cls), len(vi)), np.float32); n = np.zeros(len(cls))
    ci = {c: i for i, c in enumerate(cls)}
    for x, y in zip(Xtr, ytr):                                   # Welford running mean per color
      i = ci[y]; n[i] += 1; C[i] += (x - C[i]) / n[i]
    Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    R["WC"] = round(float(np.mean([cls[j] == y for j, y in zip((Xte @ Cn.T).argmax(1), yte)])), 4)
    if lvl == "r1":
      from sklearn.cluster import Birch
      from sklearn.metrics import normalized_mutual_info_score as NMI
      B = {}
      for th in (0.5, 0.7, 0.9):
        b = Birch(threshold=th, n_clusters=None).fit(Xtr); ktr = b.predict(Xtr); kte = b.predict(Xte)
        lab = {k: collections.Counter(y for kk, y in zip(ktr, ytr) if kk == k).most_common(1)[0][0] for k in set(ktr)}
        B[str(th)] = dict(leaves=int(len(b.subcluster_centers_)), nmi_test=round(float(NMI(yte, kte)), 4),
                          acc_test=round(float(np.mean([lab.get(k) == y for k, y in zip(kte, yte)])), 4))
      R["BIRCH"] = B
    out[lvl] = R; print(lvl, R, flush=True)
  json.dump(out, open("docs/artifacts/text_wl.json", "w"), indent=1)


if __name__ == "__main__":
  main()

"""Template retrieval census (docs/V3_TWO_TREES_RETRIEVAL_PREREG.md): is a test problem's template (gold graph shape / fine-leaf
bag) among its training neighbours' (BOW / CHORD / BOTH TF-IDF, same mention count)? And Juliet with a retrieved template prior."""
import os, sys, json, hashlib, itertools, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
from audit_context_headroom import tr, te
from audit_text_pairs import toks_of
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
ROWS, D = AF.ROWS, AF.D; KS = (1, 5, 10, 25, 50); LAMS = (0, 0.25, 0.5, 1, 2); KNN = (10, 50)
H = lambda s: hashlib.md5(s.encode()).hexdigest()[:12]
nm = lambda i: len(ROWS[i]["values"])


def t_graph(i):
  f = ROWS[i]["fnf"]; nv = 1 + max([x.get("var", -1) for x in f] + [a for x in f for a in x.get("args", [])] + [x.get("result", -1) for x in f])
  given = {x["var"] for x in f if x["ftype"] == "given"}; q = ROWS[i]["query"]
  lab = {("v", v): "q" if v == q else ("g" if v in given else "d") for v in range(nv)}
  edges = collections.defaultdict(list)
  for k, x in enumerate(f):
    if x["ftype"] == "given": continue
    lab[("f", k)] = f"{x['ftype']}:{x.get('op', '')}"
    for p, a in enumerate(x.get("args", [])): edges[("f", k)].append((f"a{p}", ("v", a))); edges[("v", a)].append((f"A{p}", ("f", k)))
    if "result" in x: edges[("f", k)].append(("r", ("v", x["result"]))); edges[("v", x["result"])].append(("R", ("f", k)))
  for _ in range(3): lab = {n: H(l + "|" + ",".join(sorted(e + ":" + lab[m] for e, m in edges[n]))) for n, l in lab.items()}
  return H(",".join(sorted(lab.values())))


t_bag = lambda i: tuple(sorted(int(c) for c in D["r2"][i, :nm(i)]))


def docs(i):
  W = [t[2] for t in toks_of(ROWS[i]["text"])]; nums = [k for k, w in enumerate(W) if w[0].isdigit()]
  br = ["B_" + ("far" if b - a - 1 > 6 else ("_".join(W[a + 1:b]) or "adj")) for a, b in zip(nums, nums[1:])]
  chord = br + [f"{x}__{y}" for x, y in zip(br, br[1:])]
  return " ".join(w for w in W if w.isalpha()), " ".join(chord)


if __name__ == "__main__":
  P = list(tr) + list(te); TG = {i: t_graph(i) for i in P}; TB = {i: t_bag(i) for i in P}; DOC = {i: docs(i) for i in P}
  mgrp = np.array([i for i in tr for _ in ROWS[i]["values"]]); fold = {}
  for f, (_, b_) in enumerate(GroupKFold(5).split(mgrp, mgrp, mgrp)):
    for g in set(mgrp[b_]): fold[g] = f
  tok = lambda s: s.split()
  V = {}
  for r, j in (("BOW", 0), ("CHORD", 1)):
    tv = TfidfVectorizer(tokenizer=tok, lowercase=False, token_pattern=None, sublinear_tf=True).fit([DOC[i][j] for i in tr])
    V[r] = tv.transform([DOC[i][j] for i in P])
  V["BOTH"] = sp.hstack([V["BOW"], V["CHORD"]]).tocsr() / np.sqrt(2)
  row = {i: k for k, i in enumerate(P)}; trn = np.array([row[i] for i in tr]); trset = np.array(tr)
  ntr = np.array([nm(i) for i in tr]); ftr = np.array([fold[i] for i in tr])
  def neighbours(rep, i, kmax=50):
    S = (V[rep][row[i]] @ V[rep][trn].T).toarray().ravel(); ok = ntr == nm(i)
    if i in fold: ok &= ftr != fold[i]
    idx = np.where(ok)[0]; o = idx[np.argsort(-S[idx])[:kmax]]; return trset[o], S[o]
  pop = {}
  for n in set(ntr):
    for key, KEY in (("TG", TG), ("TB", TB)): pop[(key, n)] = [k for k, _ in collections.Counter(KEY[i] for i in tr if nm(i) == n).most_common(50)]
  out = {"n_train": len(tr), "n_test": len(te)}; NB = {}
  jt = [i for i in te if AF.JS.get(i) is not None]
  for rep in ("BOW", "CHORD", "BOTH"):
    NB[rep] = {i: neighbours(rep, i) for i in P}
    rec = {}
    for key, KEY in (("TG", TG), ("TB", TB)):
      for k in KS:
        rec[f"{key}@{k}"] = float(np.mean([KEY[i] in {KEY[j] for j in NB[rep][i][0][:k]} for i in jt]))
        if rep == "BOW": out.setdefault("POP", {})[f"{key}@{k}"] = float(np.mean([KEY[i] in set(pop[(key, nm(i))][:k]) for i in jt]))
    out[rep] = {"recall": rec}; print(f"[rt] {rep} recall " + json.dumps({k: round(v, 3) for k, v in rec.items()}), flush=True)
  print(f"[rt] POP recall " + json.dumps({k: round(v, 3) for k, v in out["POP"].items()}), flush=True)
  # Juliet with a retrieved T-BAG prior
  def prior(rep, i, K):
    js, ss = NB[rep][i]; c = collections.Counter()
    for j, s in zip(js[:K], ss[:K]): c[TB[j]] += max(s, 0) + 1e-3
    tot = sum(c.values()); popn = pop[("TB", nm(i))]
    return lambda key: (c.get(key, 0) + 0.1 * (1.0 / (1 + popn.index(key)) if key in popn else 0) + 1e-3) / (tot + 1.0)
  def ans(split, off, Pm, rep, K, lam, vec=False):
    v = []
    for i in split:
      if AF.JS.get(i) is None: continue
      R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(Pm[off[i]:off[i] + n], 1e-9)); s = lp[np.arange(n)[None, :], R].sum(-1)
      if lam:
        pr = prior(rep, i, K); s = s + lam * np.log([pr(tuple(sorted(int(c) for c in R[k]))) for k in range(len(R))])
      v.append(int(str(vals[s.argmax()]) == ROWS[i]["gold"]))
    v = np.array(v); return v if vec else float(v.mean())
  base = {5: ".cache/PRISM_F2XC_P1024_ps5_probs.npz", 6: ".cache/PRISM_F2X_P1024_ps6_probs.npz"}; rng = np.random.default_rng(0)
  for s in (5, 6):
    Z = np.load(base[s]); Ptr, Pte = Z["oof1"].astype(np.float64), Z["te1"].astype(np.float64)
    grid = [(rep, K, lam) for rep in ("BOW", "CHORD", "BOTH") for K in KNN for lam in LAMS[1:]]
    gtr = {g: ans(tr, AF.OFF_TR, Ptr, *g) for g in grid}; g0 = ans(tr, AF.OFF_TR, Ptr, "BOW", 10, 0)
    gb = max(grid, key=lambda g: (gtr[g], -g[2]))
    v0 = ans(te, AF.OFF_TE, Pte, "BOW", 10, 0, True); v = ans(te, AF.OFF_TE, Pte, *gb, True); d = v - v0
    idx = rng.integers(0, len(d), (2000, len(d)))
    out[f"ps{s}"] = dict(chosen=list(gb), train=gtr[gb], train0=g0, base=float(v0.mean()), ANS=float(v.mean()), d=float(d.mean()),
                         d_se=float(d[idx].mean(1).std()),
                         test_all={f"{r}/{k}/{l}": round(ans(te, AF.OFF_TE, Pte, r, k, l), 4) for r, k, l in grid})
    print(f"[rt] ps{s} chosen {gb}: train OOF {gtr[gb]:.4f} (vs {g0:.4f}) | test {v.mean():.4f} vs {v0.mean():.4f} ({d.mean():+.4f}, se {d[idx].mean(1).std():.4f})", flush=True)
  json.dump(out, open("docs/artifacts/two_trees_retrieval.json", "w"), indent=1)

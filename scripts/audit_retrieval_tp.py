"""Retrieval on the transformation plane (docs/V3_TWO_TREES_RETRIEVAL_PREREG.md, Amendment A): words weighted by out-of-fold
mutual information with the template (T-BAG); retrieval, recall@k vs POP, and Juliet with the retrieved prior."""
import os, sys, json, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_retrieval as R
from audit_retrieval import AF, ROWS, KS, LAMS, KNN, t_graph, t_bag, docs, nm
from audit_context_headroom import tr, te
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize


def mi_weights(probs, TB, toks_of_p):
  """MI(presence of token; T-BAG) over the given problems, Dirichlet alpha 0.5, df >= 5."""
  N = len(probs); keys = collections.Counter(TB[i] for i in probs); df = collections.Counter(); joint = collections.Counter()
  for i in probs:
    for w in set(toks_of_p[i]): df[w] += 1; joint[(w, TB[i])] += 1
  pk = {k: c / N for k, c in keys.items()}; K = len(keys); a = 0.5; out = {}
  for w, d in df.items():
    if d < 5: continue
    pw = d / N; mi = 0.0
    for k, ck in keys.items():
      n1 = joint.get((w, k), 0)
      for pres, nwk, nw in ((1, n1, d), (0, ck - n1, N - d)):
        p_k_given = (nwk + a) / (nw + a * K)
        pj = (nw / N) * p_k_given
        if pj > 0: mi += pj * np.log(p_k_given / pk[k])
    out[w] = max(mi, 0.0)
  return out


if __name__ == "__main__":
  P = list(tr) + list(te); TG = {i: t_graph(i) for i in P}; TB = {i: t_bag(i) for i in P}; DOC = {i: docs(i) for i in P}
  TW = {i: DOC[i][0].split() for i in P}; TC = {i: DOC[i][1].split() for i in P}
  mgrp = np.array([i for i in tr for _ in ROWS[i]["values"]]); fold = {}
  for f, (_, b_) in enumerate(GroupKFold(5).split(mgrp, mgrp, mgrp)):
    for g in set(mgrp[b_]): fold[g] = f
  WS = {}                                                          # weights per fold (for train queries) and 'all' (for test)
  for f in list(range(5)) + ["all"]:
    src = [i for i in tr if f == "all" or fold[i] != f]
    WS[f] = (mi_weights(src, TB, TW), mi_weights(src, TB, TC))
  allw = WS["all"][0]; srt = sorted(allw, key=allw.get)
  out = {"top_words": [(w, round(allw[w], 4)) for w in srt[-30:][::-1]], "bottom_words": [(w, round(allw[w], 5)) for w in srt[:30]]}
  print("[tp] highest-s words: " + " ".join(w for w, _ in out["top_words"]), flush=True)
  print("[tp] lowest-s words:  " + " ".join(w for w, _ in out["bottom_words"]), flush=True)
  vocab_w = sorted({w for f in WS for w in WS[f][0]}); vocab_c = sorted({w for f in WS for w in WS[f][1]})
  iw = {w: k for k, w in enumerate(vocab_w)}; ic = {w: k for k, w in enumerate(vocab_c)}
  def vec(i, f, which):
    toks, W, ix, n = (TW[i], WS[f][0], iw, len(vocab_w)) if which == "w" else (TC[i], WS[f][1], ic, len(vocab_c))
    v = sp.lil_matrix((1, n))
    for t in set(toks):
      if t in W: v[0, ix[t]] = W[t]
    return v.tocsr()
  # query vectors use their own fold's weights; the train bank for a query uses the same weights
  ntr = np.array([nm(i) for i in tr]); ftr = np.array([fold[i] for i in tr]); trset = np.array(tr)
  BANK = {}
  for f in WS:
    Bw = normalize(sp.vstack([vec(i, f, "w") for i in tr])); Bc = normalize(sp.vstack([vec(i, f, "c") for i in tr]))
    BANK[f] = {"TP-WORDS": Bw, "TP-CHORD": Bc, "TP-BOTH": normalize(sp.hstack([Bw, Bc]).tocsr())}
  def qvec(i, rep):
    f = fold.get(i, "all"); w = normalize(vec(i, f, "w")); c = normalize(vec(i, f, "c"))
    return f, {"TP-WORDS": w, "TP-CHORD": c, "TP-BOTH": normalize(sp.hstack([w, c]).tocsr())}[rep]
  def neighbours(rep, i, kmax=50):
    f, q = qvec(i, rep); S = (q @ BANK[f][rep].T).toarray().ravel(); ok = ntr == nm(i)
    if i in fold: ok &= ftr != fold[i]
    idx = np.where(ok)[0]; o = idx[np.argsort(-S[idx])[:kmax]]; return trset[o], S[o]
  R.NB_override = {}
  jt = [i for i in te if AF.JS.get(i) is not None]; NB = {}
  pop = {}
  for n in set(ntr): pop[("TB", n)] = [k for k, _ in collections.Counter(TB[i] for i in tr if nm(i) == n).most_common(50)]
  for rep in ("TP-WORDS", "TP-CHORD", "TP-BOTH"):
    NB[rep] = {i: neighbours(rep, i) for i in P}
    rec = {f"{key}@{k}": float(np.mean([KEY[i] in {KEY[j] for j in NB[rep][i][0][:k]} for i in jt]))
           for key, KEY in (("TG", TG), ("TB", TB)) for k in KS}
    out[rep] = {"recall": rec}; print(f"[tp] {rep} recall " + json.dumps({k: round(v, 3) for k, v in rec.items()}), flush=True)
  def prior(rep, i, K):
    js, ss = NB[rep][i]; c = collections.Counter()
    for j, s in zip(js[:K], ss[:K]): c[TB[j]] += max(s, 0) + 1e-3
    tot = sum(c.values()); popn = pop[("TB", nm(i))]
    return lambda key: (c.get(key, 0) + 0.1 * (1.0 / (1 + popn.index(key)) if key in popn else 0) + 1e-3) / (tot + 1.0)
  def ans(split, off, Pm, rep, K, lam, vec_=False):
    v = []
    for i in split:
      if AF.JS.get(i) is None: continue
      Rs, vals = AF.JS[i]; n = Rs.shape[1]; lp = np.log(np.maximum(Pm[off[i]:off[i] + n], 1e-9)); s = lp[np.arange(n)[None, :], Rs].sum(-1)
      if lam: pr = prior(rep, i, K); s = s + lam * np.log([pr(tuple(sorted(int(c) for c in Rs[k]))) for k in range(len(Rs))])
      v.append(int(str(vals[s.argmax()]) == ROWS[i]["gold"]))
    v = np.array(v); return v if vec_ else float(v.mean())
  base = {5: ".cache/PRISM_F2XC_P1024_ps5_probs.npz", 6: ".cache/PRISM_F2X_P1024_ps6_probs.npz"}; rng = np.random.default_rng(0)
  for s in (5, 6):
    Z = np.load(base[s]); Ptr, Pte = Z["oof1"].astype(np.float64), Z["te1"].astype(np.float64)
    grid = [(rep, K, lam) for rep in ("TP-WORDS", "TP-CHORD", "TP-BOTH") for K in KNN for lam in LAMS[1:]]
    gtr = {g: ans(tr, AF.OFF_TR, Ptr, *g) for g in grid}; g0 = ans(tr, AF.OFF_TR, Ptr, "TP-WORDS", 10, 0)
    gb = max(grid, key=lambda g: (gtr[g], -g[2]))
    v0 = ans(te, AF.OFF_TE, Pte, "TP-WORDS", 10, 0, True); v = ans(te, AF.OFF_TE, Pte, *gb, True); d = v - v0
    idx = rng.integers(0, len(d), (2000, len(d)))
    out[f"ps{s}"] = dict(chosen=list(gb), train=gtr[gb], train0=g0, base=float(v0.mean()), ANS=float(v.mean()), d=float(d.mean()), d_se=float(d[idx].mean(1).std()))
    print(f"[tp] ps{s} chosen {gb}: train OOF {gtr[gb]:.4f} (vs {g0:.4f}) | test {v.mean():.4f} vs {v0.mean():.4f} ({d.mean():+.4f}, se {d[idx].mean(1).std():.4f})", flush=True)
  json.dump(out, open("docs/artifacts/two_trees_retrieval_tp.json", "w"), indent=1)

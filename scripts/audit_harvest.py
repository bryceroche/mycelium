"""Harvest read (docs/V3_PRISM_HARVEST_PREREG.md): a nested word tree (1024 -> 256 -> 64) from Llama-3.2-1B's embedding TABLE
(a lookup; no forward pass), fit on train words; tree keys added to the CROSSING arm; the knots instrument unchanged."""
import os, sys, json, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
import prism_knots as PK
from audit_knots import full, CS
from audit_context_headroom import feats, tr, te
from audit_text_pairs import toks_of
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans, AgglomerativeClustering
from joblib import Parallel, delayed
ROWS, NC = AF.ROWS, AF.NC
WDIR = os.environ.get("HV_LLAMA", os.path.expanduser("~/mycelium/.cache/llama-3.2-1b-weights"))
WORDP = ("w:", "s:", "wl:", "wr:", "p-2:", "p-1:", "p+1:", "p+2:", "xl:", "xr:")


def word_tree():
  from safetensors import safe_open
  from tokenizers import Tokenizer
  tok = Tokenizer.from_file(os.path.join(WDIR, "tokenizer.json"))
  with safe_open(os.path.join(WDIR, "model.safetensors"), "pt") as f: E = f.get_tensor("model.embed_tokens.weight").float().numpy()
  words = lambda split: {t[2] for i in split for t in toks_of(ROWS[i]["text"]) if t[2].isalpha()}
  wtr = sorted(words(tr)); wall = sorted(words(tr) | words(te))
  def vec(w):
    ids = tok.encode(" " + w, add_special_tokens=False).ids; v = E[ids].mean(0); return v / np.linalg.norm(v)
  V = {w: vec(w) for w in wall}; Xw = np.stack([V[w] for w in wtr])
  km = KMeans(1024, n_init=4, random_state=0).fit(Xw); cen = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
  up = {k: AgglomerativeClustering(k, linkage="ward").fit(cen).labels_ for k in (256, 64)}
  leaf = {w: int(np.argmax(cen @ V[w])) for w in wall}
  return {w: (leaf[w], int(up[256][leaf[w]]), int(up[64][leaf[w]])) for w in wall}, len(wtr), len(wall)


def treekeys(d, T):
  out = {}
  for k, v in d.items():
    for p in WORDP:
      if k.startswith(p):
        w = k[len(p):]
        if w in T:
          for lv, c in zip((1024, 256, 64), T[w]): kk = f"{p}c{lv}:{c}"; out[kk] = out.get(kk, 0) + v
        break
  return out


if __name__ == "__main__":
  T, ntr, nall = word_tree(); print(f"[hv] word tree: {ntr} train words, {nall} words placed; levels 1024/256/64", flush=True)
  B = {i: feats(i, "SENT") for i in list(tr) + list(te)}; K = {i: PK.knot_feats(ROWS[i]) for i in list(tr) + list(te)}
  base = lambda i, m: {**B[i][m], **K[i][0][m], **K[i][1][m]}
  arm_dicts = {"CROSSING": base, "HARVEST": lambda i, m: (lambda d: {**d, **treekeys(d, T)})(base(i, m))}
  grp = np.array([i for i in tr for _ in ROWS[i]["values"]]); folds = list(GroupKFold(5).split(grp, grp, grp))
  cnt = np.bincount(AF.Y_TR, minlength=NC); cte = cnt[AF.Y_TE]
  BANDS = {"lt30": cte < 30, "30_100": (cte >= 30) & (cte < 100), "ge100": cte >= 100}
  tailp = [i for i in te if AF.JS.get(i) is not None and (cnt[AF.D["r2"][i, :len(ROWS[i]["values"])]] < 100).any()]
  trw = {t[2] for i in tr for t in toks_of(ROWS[i]["text"])}
  unsp = [i for i in te if AF.JS.get(i) is not None and any(t[2].isalpha() and t[2] not in trw for t in toks_of(ROWS[i]["text"]))]
  out = {"tree": dict(train_words=ntr, words=nall)}; PTE = {}
  for name, fd in arm_dicts.items():
    dv = DictVectorizer(); Xtr = dv.fit_transform([fd(i, m) for i in tr for m in range(len(ROWS[i]["values"]))])
    Xte = dv.transform([fd(i, m) for i in te for m in range(len(ROWS[i]["values"]))])
    def oof(C):
      P = np.zeros((Xtr.shape[0], NC))
      for a, b_ in folds: P[b_] = full(LogisticRegression(C=C, max_iter=1000).fit(Xtr[a], AF.Y_TR[a]), Xtr[b_])
      return AF.ans_read(tr, AF.OFF_TR, P)["ANS"]
    gtr = dict(zip(CS, Parallel(n_jobs=4, backend="loky")(delayed(oof)(C) for C in CS))); C = max(CS, key=lambda c: (gtr[c], -c))
    P = full(LogisticRegression(C=C, max_iter=1000).fit(Xtr, AF.Y_TR), Xte); PTE[name] = P; ok = P.argmax(-1) == AF.Y_TE
    out[name] = dict(n_feats=Xtr.shape[1], C=C, train_ANS={str(k): round(v, 4) for k, v in gtr.items()}, ANS=AF.ans_read(te, AF.OFF_TE, P)["ANS"],
                     ANS_tail=AF.ans_read(tailp, AF.OFF_TE, P)["ANS"], ANS_unseen=AF.ans_read(unsp, AF.OFF_TE, P)["ANS"], n_unseen=len(unsp),
                     fine=float(ok.mean()), **{b: float(ok[m].mean()) for b, m in BANDS.items()})
    print(f"[hv] {name} " + json.dumps(out[name], default=lambda x: round(x, 4)), flush=True)
    if name == "CROSSING": assert abs(out[name]["ANS"] - 0.1692) <= 0.002, "CROSSING does not reproduce the banked knots arm"
  def per_problem(P):
    v = []
    for i in te:
      if AF.JS.get(i) is None: continue
      R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(P[AF.OFF_TE[i]:AF.OFF_TE[i] + n], 1e-9))
      v.append(int(str(vals[lp[np.arange(n)[None, :], R].sum(-1).argmax()]) == ROWS[i]["gold"]))
    return np.array(v)
  d = per_problem(PTE["HARVEST"]) - per_problem(PTE["CROSSING"]); idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
  out["HARVEST"]["dANS"] = float(d.mean()); out["HARVEST"]["dANS_se"] = float(d[idx].mean(1).std())
  print(f"[hv] CROSSING {out['CROSSING']['ANS']:.4f} | HARVEST {out['HARVEST']['dANS']:+.4f} (se {out['HARVEST']['dANS_se']:.4f})", flush=True)
  json.dump(out, open("docs/artifacts/prism_harvest.json", "w"), indent=1)

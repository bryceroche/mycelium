"""Steps with roles and units (docs/V3_TWO_TREES_STEPS_PREREG.md, Amendment A)."""
import json, collections, sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_motifs import ROWS, tr, te
from audit_steps import steps
RATE = {"per", "each", "every", "a", "an"}
alpha = lambda w: w.isalpha()
if os.environ.get("STEP_UNITS") == "concept":
  from audit_retrieval import docs, t_bag
  from audit_retrieval_tp import mi_weights
  _TB = {i: t_bag(i) for i in tr}; _TW = {i: docs(i)[0].split() for i in tr}; _S = mi_weights(tr, _TB, _TW)
  _med = float(np.median(list(_S.values())))
  alpha = lambda w: w.isalpha() and (w not in _S or _S[w] < _med)
  print(f"[sr] concept-plane units: {sum(1 for v in _S.values() if v < _med)} of {len(_S)} df>=5 words below median s {_med:.5f}", flush=True)


def mention_info(T, m):
  unit = next((T[m + o] for o in range(1, 5) if m + o < len(T) and alpha(T[m + o]) and T[m + o] not in RATE), None)
  rate, den = False, None
  for o in range(1, 4):
    if m + o < len(T) and T[m + o] in RATE:
      rate = True; den = next((T[m + o + j] for j in (1, 2) if m + o + j < len(T) and alpha(T[m + o + j])), None); break
  return unit, rate, den


def roles(i):
  r = ROWS[i]; f = r["fnf"]; T = r["toks"]; gv = [x["var"] for x in f if x["ftype"] == "given"]; gidx = {v: k for k, v in enumerate(gv)}
  rel = [x for x in f if x["ftype"] == "rel"]; prod = {x["result"]: k for k, x in enumerate(rel)}
  info = {}
  for v, k in gidx.items():
    ms = [mention_info(T, m) for m in r["mentions"][k]]
    info[v] = (collections.Counter(u for u, _, _ in ms if u).most_common(1)[0][0] if any(u for u, _, _ in ms) else None,
               any(x for _, x, _ in ms), next((d for _, _, d in ms if d), None))
  def units_below(v, seen=0):
    if v in gidx: return {info[v][0]} - {None}
    if v not in prod or seen > 8: return set()
    return set().union(*[units_below(a, seen + 1) for a in rel[prod[v]]["args"]])
  Q = T[r["q_tok"]:]; qu = next((Q[k + 1] for k in range(len(Q) - 1) if Q[k] in ("many", "much") and alpha(Q[k + 1])), None)
  out = []
  for x in rel:
    t = {}
    U = []
    for p, a in enumerate(x["args"][:2]):
      if a in gidx:
        u, rt, den = info[a]; U.append(({u} - {None}, rt, den))
        t[f"R{p}:rate={int(rt)}"] = 1
        if den: t[f"R{p}:den={den}"] = 1
      else:
        ub = units_below(a); U.append((ub, False, None)); t[f"R{p}:notebook"] = 1
        for u in ub: t[f"R{p}:nb_unit={u}"] = 1
      for u in U[-1][0]: t[f"R{p}:unit={u}"] = 1
      if qu and qu in U[-1][0]: t[f"R{p}:q_unit"] = 1
      if qu and U[-1][2] == qu: t[f"R{p}:q_den"] = 1
    if len(U) == 2:
      (u0, r0, d0), (u1, r1, d1) = U
      t["P:same_unit"] = int(bool(u0 & u1))
      t["P:u0=den1"] = int(d1 in u0) if d1 else 0; t["P:u1=den0"] = int(d0 in u1) if d0 else 0
      t["P:rates"] = f"{int(r0)}{int(r1)}"; t[f"P:rates={int(r0)}{int(r1)}"] = 1
    out.append(t)
  return out


if __name__ == "__main__":
  S = {i: steps(i) for i in tr + te}; RL = {i: roles(i) for i in tr + te}
  def flat(P): return [(i, s, rl) for i in P for s, rl in zip(S[i], RL[i])]
  Ftr, Fte = flat(tr), flat(te); grp = np.array([i for i, _, _ in Ftr]); out = {}
  for arm in ("TEXT+STRUCT", "ROLES"):
    feat = (lambda s, rl: {**s["struct"], **s["text"]}) if arm == "TEXT+STRUCT" else (lambda s, rl: {**s["struct"], **s["text"], **{k: v for k, v in rl.items() if not isinstance(v, str)}})
    dv = DictVectorizer(); Xtr = dv.fit_transform([feat(s, rl) for _, s, rl in Ftr]); Xte = dv.transform([feat(s, rl) for _, s, rl in Fte])
    ytr = np.array([s["op"] for _, s, _ in Ftr]); yte = np.array([s["op"] for _, s, _ in Fte]); kte = np.array([s["kind"] for _, s, _ in Fte])
    best = None
    for C in (0.1, 0.3, 1, 3):
      acc = [(LogisticRegression(C=C, max_iter=3000).fit(Xtr[a], ytr[a]).predict(Xtr[b]) == ytr[b]).mean() for a, b in GroupKFold(5).split(Xtr, ytr, grp)]
      if best is None or np.mean(acc) > best[1]: best = (C, float(np.mean(acc)))
    m = LogisticRegression(C=best[0], max_iter=3000).fit(Xtr, ytr); p = m.predict(Xte)
    rec = {"C": best[0], "train_oof": best[1], "test": float((p == yte).mean()),
           **{f"test_{k}": float((p[kte == k] == yte[kte == k]).mean()) for k in ("leaf", "mixed", "pure")},
           "div->mul": int(((yte == "div") & (p == "mul")).sum()), "sub->add": int(((yte == "sub") & (p == "add")).sum()),
           "mul->div": int(((yte == "mul") & (p == "div")).sum()), "add->sub": int(((yte == "add") & (p == "sub")).sum())}
    if arm == "ROLES":
      names = dv.get_feature_names_out(); rf = [j for j, n in enumerate(names) if n[:2] in ("R0", "R1", "P:")]
      rec["top_role_feats"] = {c: [names[j] for j in sorted(rf, key=lambda j: -m.coef_[k][j])[:10]] for k, c in enumerate(m.classes_)}
    out[arm] = rec; print(f"[sr] {arm} " + json.dumps({k: v for k, v in rec.items() if k != "top_role_feats"}), flush=True)
  for c, ws in out["ROLES"]["top_role_feats"].items(): print("[sr] roles", c, " ".join(ws))
  json.dump(out, open("docs/artifacts/two_trees_steps_roles" + ("_concept" if os.environ.get("STEP_UNITS") == "concept" else "") + ".json", "w"), indent=1)

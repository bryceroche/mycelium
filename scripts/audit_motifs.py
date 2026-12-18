"""Motif census (docs/V3_TWO_TREES_MOTIFS_PREREG.md): M1 = op + argument kinds + result kind; M2 = producer -> port -> consumer.
Coverage of test problems by top-N train-built libraries vs whole templates."""
import json, collections, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROWS = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]
tr = [i for i, r in enumerate(ROWS) if not r["test"]]; te = [i for i, r in enumerate(ROWS) if r["test"]]


def motifs(r):
  f = r["fnf"]; given = {x["var"] for x in f if x["ftype"] == "given"}; q = r["query"]
  rel = [x for x in f if x["ftype"] == "rel"]; prod = {x["result"]: k for k, x in enumerate(rel)}
  kind = lambda v: "g" if v in given else "d"
  m1 = [f"{x['op']}({','.join(kind(a) for a in x['args'])})->{'q' if x['result'] == q else 'i'}" for x in rel]
  m2 = set()
  for k, x in enumerate(rel):
    for p, a in enumerate(x["args"]):
      if a in prod: m2.add(f"{m1[prod[a]]} =>{p} {m1[k]}")
  return m1, m2


if __name__ == "__main__":
  from audit_retrieval import t_graph
  M = {i: motifs(ROWS[i]) for i in tr + te}; TG = {i: t_graph(i) for i in tr + te}
  c1 = collections.Counter(m for i in tr for m in set(M[i][0])); c2 = collections.Counter(m for i in tr for m in M[i][1])
  cg = collections.Counter(TG[i] for i in tr); nm = lambda i: len(ROWS[i]["values"])
  out = {"distinct_train": {"M1": len(c1), "M2": len(c2), "T-GRAPH": len(cg)},
         "test_seen_in_train": {"M1": float(np.mean([m in c1 for i in te for m in M[i][0]])),
                                "M2": float(np.mean([m in c2 for i in te for m in M[i][1]] or [1])),
                                "T-GRAPH": float(np.mean([TG[i] in cg for i in te]))}}
  cov = {}
  for N in (10, 25, 50, 100):
    L1 = {m for m, _ in c1.most_common(N)}; L2 = {m for m, _ in c2.most_common(N)}; LG = {m for m, _ in cg.most_common(N)}
    LGn = {n: {k for k, _ in collections.Counter(TG[i] for i in tr if nm(i) == n).most_common(N)} for n in {nm(i) for i in tr}}
    cov[N] = {"M1": float(np.mean([set(M[i][0]) <= L1 for i in te])),
              "M1+M2": float(np.mean([set(M[i][0]) <= L1 and M[i][1] <= L2 for i in te])),
              "M2_only": float(np.mean([M[i][1] <= L2 for i in te])),
              "T-GRAPH_global": float(np.mean([TG[i] in LG for i in te])),
              "T-GRAPH_per_count": float(np.mean([TG[i] in LGn.get(nm(i), set()) for i in te]))}
  out["coverage"] = cov
  out["per_problem"] = {"M1_mean": float(np.mean([len(M[i][0]) for i in te])), "M2_mean": float(np.mean([len(M[i][1]) for i in te])),
                        "M1_hist": dict(collections.Counter(len(M[i][0]) for i in te))}
  combos = collections.Counter(tuple(sorted(M[i][1])) for i in tr)
  out["m2_combinations_train"] = {"distinct": len(combos), "singletons": sum(1 for v in combos.values() if v == 1)}
  out["top_M1"] = c1.most_common(15); out["top_M2"] = c2.most_common(15)
  print(json.dumps({k: v for k, v in out.items() if k not in ("top_M1", "top_M2")}, indent=1))
  for m, n in out["top_M1"]: print("M1", n, m)
  for m, n in out["top_M2"][:10]: print("M2", n, m)
  json.dump(out, open("docs/artifacts/two_trees_motifs.json", "w"), indent=1)

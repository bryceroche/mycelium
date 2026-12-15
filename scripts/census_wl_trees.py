"""Zero-GPU, descriptive (no bars, no model): do the GSM8K gold graphs grow a coarse-to-fine tree BY PURE MATH?
Weisfeiler-Lehman refinement on each bipartite factor graph (vars <-> factors). Round 0 colors come from the contract schema only:
var = given | unknown (+ query flag); factor = op. Edges are labelled by the schema's role (arg / result; sub: minuend / subtrahend).
Round t+1: color = hash(own color, sorted multiset of (role, neighbour color)). Each round refines the last, so the colors form a
TREE (every round-t+1 color has exactly one round-t parent), deterministic, order-free and invariant to relabelling vars.
Per round, separately for the TRANSFORMATION side (factor nodes) and the CONCEPT side (var nodes):
  colors       distinct colors corpus-wide
  recur5       share of nodes whose color occurs in >= 5 distinct problems (tree_db's promote-by-recurrence rule)
  H(leaf|t)    conditional entropy (bits) of the node's FINAL color given its round-t ancestor (how much is left to descend)
Source: the rel-DSL rows with a gsm8k pkey (one problem = one source; resampled variants share structure).
Usage: python scripts/census_wl_trees.py -> docs/artifacts/census_wl_trees.json"""
import json, hashlib, collections, math

ROUNDS = 8


def H(s): return hashlib.sha1(s.encode()).hexdigest()[:16]


def wl(t):
  facs = [f for f in t["facs"] if f["ftype"] == "rel"]; givens = {f["var"] for f in t["facs"] if f["ftype"] == "given"}
  vs = sorted({v for f in facs for v in f["args"] + [f["result"]]} | givens)
  col = {("v", v): ("G" if v in givens else "U") + ("Q" if v == t["query"] else "") for v in vs}
  for i, f in enumerate(facs): col[("f", i)] = f["op"]
  adj = collections.defaultdict(list)
  for i, f in enumerate(facs):
    for j, a in enumerate(f["args"]):
      role = ("min" if j == 0 else "sbt") if f["op"] == "sub" else "arg"; adj[("f", i)].append((role, ("v", a))); adj[("v", a)].append((role, ("f", i)))
    adj[("f", i)].append(("res", ("v", f["result"]))); adj[("v", f["result"])].append(("res", ("f", i)))
  hist = [dict(col)]
  for _ in range(ROUNDS):
    col = {n: H(col[n] + "|" + ",".join(sorted(r + ":" + col[m] for r, m in adj[n]))) for n in col}; hist.append(dict(col))
  return hist


def main():
  probs = {}
  for l in open(".cache/rel_dsl_rows.jsonl"):
    t = json.loads(l)
    if str(t.get("pkey", "")).startswith("gsm8k:"): probs.setdefault(t["pkey"], t)   # one structure per problem
  nodes = []                                                                         # (side, problem, [color per round])
  for pk, t in probs.items():
    hist = wl(t)
    for n in hist[0]: nodes.append(("T" if n[0] == "f" else "C", pk, [h[n] for h in hist]))
  out = dict(problems=len(probs), rounds={})
  for side in ("T", "C"):
    S = [x for x in nodes if x[0] == side]; rows = []
    for r in range(ROUNDS + 1):
      src = collections.defaultdict(set)
      for _, pk, c in S: src[c[r]].add(pk)
      recur = sum(len(src[c[r]]) >= 5 for _, pk, c in S) / len(S)
      joint = collections.Counter((c[r], c[-1]) for _, _, c in S); anc = collections.Counter(c[r] for _, _, c in S)
      h = -sum(n / len(S) * math.log2(n / anc[a]) for (a, _), n in joint.items())
      rows.append(dict(round=r, colors=len(src), recur5=round(recur, 4), H_leaf_given_round=round(h, 3)))
    out["rounds"][side] = rows; out[side + "_nodes"] = len(S)
    print({"T": "TRANSFORMATION (factors)", "C": "CONCEPT (vars)"}[side], "nodes", len(S))
    for x in rows: print("  ", x)
  print("problems", len(probs))
  json.dump(out, open("docs/artifacts/census_wl_trees.json", "w"), indent=1)


if __name__ == "__main__":
  main()

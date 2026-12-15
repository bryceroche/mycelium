"""Prism Form 1 fixture builder (docs/V3_PRISM_FORM1_PREREG.md §1, §7 B4) + witnesses FW-2 and FW-4. CPU, zero weights.
One row per GSM8K problem (rel-DSL train rows with a gsm8k pkey, one structure per problem, <= 5 givens, every given has a text mention).
Per row: text tokens, each given's mention token indices and value, the FORWARD NORMAL FORM graph (every factor oriented by the var that
forced propagation solves with it; 'div' exists only here), round-1 / round-2 WL colors per given on the FNF graph (prism_juliet.wl2 = census wl + div num/den roles, B6),
pair labels (two givens share a factor; orientation-free), gold, and the split (sha1(pkey) % 5 == 0 -> test).
FW-2: FNF solves to the raw graph's values on every row; wl() on FNF is deterministic and invariant to relabelling the vars.
FW-4: no pkey and no identical text on both sides of the split.
Usage: python scripts/build_prism_fixture.py -> .cache/prism_f1_fixture.jsonl (not in git) + docs/artifacts/prism_fixture.json"""
import sys, json, hashlib, random, itertools, collections
from fractions import Fraction as F
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from mycelium import rel_dsl as RD
from census_wl_trees import wl
from prism_juliet import wl2
from audit_text_pairs import toks_of, tok_idx, sentences_end

MAXG = 5


def fnf(t):
  """Forced propagation over the raw graph; each factor is re-written so the var it solves is the result. Returns (fnf facs, values)."""
  giv = [f for f in t["facs"] if f["ftype"] == "given"]; val = {f["var"]: F(f["value"]) for f in giv}; out = [dict(f) for f in giv]
  done = set(); changed = True
  while changed:
    changed = False
    for i, f in enumerate(t["facs"]):
      if f["ftype"] != "rel" or i in done: continue
      unk = [u for u in set(RD.fvars(f)) if u not in val]
      if len(unk) != 1: continue
      v = unk[0]; x = RD.solve_for(f, v, val)
      if x is None: continue
      val[v] = x; done.add(i); changed = True; a, r, op = list(f["args"]), f["result"], f["op"]
      if v == r: out.append(dict(ftype="rel", op=op, args=a, result=r)); continue
      if a.count(v) != 1: return None, val                              # x appears twice as an arg: not a binary forward step
      o = a[1 - a.index(v)] if len(a) == 2 else None
      if o is None: return None, val
      if op == "add": g = dict(op="sub", args=[r, o])
      elif op == "mul": g = dict(op="div", args=[r, o])
      elif op == "sub": g = dict(op="add", args=[r, o]) if a.index(v) == 0 else dict(op="sub", args=[o, r])
      else: return None, val
      out.append(dict(ftype="rel", result=v, **g))
  return out, val


def fnf_eval(facs, val0):
  val = dict(val0)
  for f in facs:
    if f["ftype"] != "rel": continue
    x, y = (val[u] for u in f["args"])
    val[f["result"]] = {"add": x + y, "sub": x - y, "mul": x * y, "div": x / y if y else None}[f["op"]]
  return val


def wl_fnf(facs, query):
  """census wl() over FNF with B6's div roles (num / den): prism_juliet.wl2."""
  return wl2(facs, query)


def relabel(facs, query, seed):
  vs = sorted({v for f in facs for v in RD.fvars(f)}); p = vs[:]; random.Random(seed).shuffle(p); m = dict(zip(vs, p))
  g = [dict(f, var=m[f["var"]]) if f["ftype"] == "given" else dict(f, args=[m[a] for a in f["args"]], result=m[f["result"]]) for f in facs]
  random.Random(seed + 1).shuffle(g)
  return g, m[query], m


def main():
  mix = open(".cache/form_mix_pm35c.jsonl").readlines(); seen = set(); R = collections.Counter(); rows = []
  for l in open(".cache/rel_dsl_rows.jsonl"):
    t = json.loads(l)
    if t["split"] != "train" or not str(t.get("pkey", "")).startswith("gsm8k:") or t["pkey"] in seen: continue
    seen.add(t["pkey"]); R["problems"] += 1
    giv = [f for f in t["facs"] if f["ftype"] == "given"]
    if len(giv) > MAXG: R["skip_givens"] += 1; continue
    r = json.loads(mix[t["row"]]); m = r.get("mentions") or {}; toks = toks_of(r["text"])
    ment = {f["var"]: tok_idx(toks, m.get(str(f["var"])) or []) for f in giv}
    if any(not x for x in ment.values()): R["skip_unmentioned"] += 1; continue
    g, val = fnf(t)
    if g is None or t["query"] not in val: R["skip_not_forward"] += 1; continue
    # FW-2a: FNF evaluates to the raw propagation's values (incl. the query = gold)
    v2 = fnf_eval(g, {f["var"]: F(f["value"]) for f in giv})
    R["fw2a_n"] += 1; R["fw2a_miss"] += int(any(v2.get(k) != x for k, x in val.items()) or v2[t["query"]] != F(t["gold"]))
    h = wl_fnf(g, t["query"])
    # FW-2b: deterministic + relabel-invariant per-given colors (as multisets per round, and per given through the map)
    g2, q2, mp = relabel(g, t["query"], R["problems"]); h2 = wl_fnf(g2, q2); bad = False
    for rd in (1, 2):
      for f in giv: bad |= h[rd][("v", f["var"])] != h2[rd][("v", mp[f["var"]])]
    R["fw2b_n"] += 1; R["fw2b_miss"] += int(bad or wl_fnf(g, t["query"])[2] != h[2])
    raw = wl(t)
    R["givens"] += len(giv); R["r2_changed_by_fnf"] += sum(raw[2][("v", f["var"])] != h[2][("v", f["var"])] for f in giv)
    co = set()
    for f in g:
      if f["ftype"] == "rel": co |= set(itertools.combinations(sorted(set(f["args"]) | {f["result"]}), 2))
    gv = [f["var"] for f in giv]
    rows.append(dict(pkey=t["pkey"], test=int(hashlib.sha1(t["pkey"].encode()).hexdigest(), 16) % 5 == 0, text=r["text"],
                     toks=[x[2] for x in toks], q_tok=sum(s < sentences_end(r["text"]) for s, _, _ in toks),
                     givens=gv, values=[str(F(f["value"])) for f in giv], mentions=[ment[v] for v in gv],
                     r1=[h[1][("v", v)] for v in gv], r2=[h[2][("v", v)] for v in gv],
                     pairs=[[i, j, int((gv[i], gv[j]) in co or (gv[j], gv[i]) in co)] for i, j in itertools.combinations(range(len(gv)), 2)],
                     gold=t["gold"], fnf=g, query=t["query"]))
  # FW-4: disjoint by problem and by text
  tr = [x for x in rows if not x["test"]]; te = [x for x in rows if x["test"]]
  fw4 = dict(pkey_overlap=len({x["pkey"] for x in tr} & {x["pkey"] for x in te}), text_overlap=len({x["text"] for x in tr} & {x["text"] for x in te}))
  with open(".cache/prism_f1_fixture.jsonl", "w") as fh:
    for x in rows: fh.write(json.dumps(x) + "\n")
  r1c = collections.Counter(c for x in tr for c in x["r1"]); r2c = collections.Counter(c for x in tr for c in x["r2"])
  out = dict(counts=dict(R), rows=len(rows), train=len(tr), test=len(te), FW4=fw4,
             FW2=dict(PASS=R["fw2a_miss"] == 0 and R["fw2b_miss"] == 0),
             FW4_PASS=fw4["pkey_overlap"] == 0 and fw4["text_overlap"] == 0,
             r2_changed_by_fnf=round(R["r2_changed_by_fnf"] / R["givens"], 4),
             train_r1_colors=len(r1c), train_r2_colors=len(r2c),
             test_r2_unseen_share=round(sum(c not in r2c for x in te for c in x["r2"]) / max(1, sum(len(x["r2"]) for x in te)), 4))
  for k, v in out.items(): print(k, v)
  json.dump(out, open("docs/artifacts/prism_fixture.json", "w"), indent=1)


if __name__ == "__main__":
  main()

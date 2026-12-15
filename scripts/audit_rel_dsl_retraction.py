"""Zero-GPU RETRACTION WITNESS (truth maintenance; docs/V3_REL_DSL_WEAVE_PREREG.md part B). Symbolic, on MID + DEEP gold graphs.
For each item and each corruption kind REWIRE / OP (the corruption harness's draws, rng-identical):
  1. STREAM: propagate the corrupted graph to its fixed point, recording for every derived value its JUSTIFICATION (the set of rel factors
     it rests on). Conflicts are recorded, not fatal (the stream keeps going).
  2. RETRACT: the bad factor is identified (oracle: we know which; part B's diagnosis read covers not knowing). Un-commit exactly the
     values whose justification contains it; keep the rest.
  3. RESUME: restore the gold factor and propagate incrementally from the kept state.
Witnesses (logic; a miss is a bug): W1 every kept value equals its gold value; W2 the resumed state equals the from-scratch gold state
(every value, and the query == gold). Reads: KEPT share (of the corrupted run's values, how much of the cloth survives), COLLATERAL (values
un-committed although they happened to equal gold). DIAGNOSIS (CHECKSUM arm wipeouts, no oracle): the single-factor retractions inside
the conflict core that leave the graph consistent; the bad factor must be one of them (W3); the read is how many.
Usage: python scripts/audit_rel_dsl_retraction.py -> docs/artifacts/rel_dsl_retraction.json"""
import sys, json
from fractions import Fraction
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from mycelium import rel_dsl as RD
import audit_rel_dsl_corruption as C


def stream(facs, val=None, just=None, extra=None):
  """Forced-only propagation to the fixed point; never stops on a conflict. -> val, just, conflicts (factor ids)."""
  val = dict(val or {}); just = dict(just or {})
  if not val:
    for f in facs:
      if f["ftype"] == "given": val[f["var"]] = Fraction(f["value"]); just[f["var"]] = frozenset()
  if extra is not None and extra[0] not in val: val[extra[0]] = extra[1]; just[extra[0]] = frozenset()
  rel = [i for i, f in enumerate(facs) if f["ftype"] == "rel"]; changed = True
  while changed:
    changed = False
    for i in rel:
      f = facs[i]; vs = set(RD.fvars(f)); unk = [u for u in vs if u not in val]
      if len(unk) == 1:
        x = RD.solve_for(f, unk[0], val)
        if x is None: continue
        val[unk[0]] = x; just[unk[0]] = frozenset({i}).union(*[just[u] for u in vs if u != unk[0]]); changed = True
  conf = [i for i in rel if all(u in val for u in RD.fvars(facs[i])) and not C.holds(facs[i], val)]
  return val, just, conf


def main():
  tr, sh, mid, deep = RD.load_depth2(0.03125); out = {}; W = dict(w1_miss=0, w2_miss=0, w3_miss=0, n=0, n_diag=0)
  for nm, S in (("mid", mid), ("deep", deep)):
    kept, coll, diag = [], [], []
    for j, t in enumerate(S):
      gv = C.gold_values(t); rng = np.random.default_rng(20261214 + 7919 * j + (0 if nm == "mid" else 10 ** 6))
      C.units(t, rng); cands = [v for v in t["der"] if v != t["query"]]; ck = int(rng.choice(cands)) if cands else None
      gold_val, _, _ = stream(t["facs"])
      for kind in ("DROP", "REWIRE", "OP"):
        facs, bad = C.corrupt(t, kind, rng)                         # same draw order as the corruption harness
        if kind == "DROP": continue
        W["n"] += 1
        val, just, conf = stream(facs)
        der = [v for v in val if just[v]]                            # derived (non-given) values of the corrupted stream
        keep = {v: x for v, x in val.items() if bad not in just[v]}; kj = {v: just[v] for v in keep}
        if any(keep[v] != gv[v] for v in keep if v in gv): W["w1_miss"] += 1
        if der: kept.append(sum(1 for v in der if v in keep) / len(der))
        coll.append(sum(1 for v in der if v not in keep and val[v] == gv.get(v)))
        fixed = list(facs); fixed[bad] = t["facs"][bad]
        rv, _, rc = stream(fixed, keep, kj)
        if rc or rv != gold_val or rv.get(t["query"]) != t["gold"]: W["w2_miss"] += 1
        if ck is not None:                                           # diagnosis without the oracle (CHECKSUM arm)
          _, _, cf = stream(facs, extra=(ck, gv[ck]))
          r = C.propagate(facs, t["query"], (ck, gv[ck]))
          if r["bad"] is not None and r["bad"] != -1:
            core = [i for i in r["core"] if facs[i]["ftype"] == "rel"]; ok = []
            for c in core:
              sub = [g for k_, g in enumerate(facs) if k_ != c]
              _, _, cc = stream(sub, extra=(ck, gv[ck]))
              if not cc: ok.append(c)
            W["n_diag"] += 1; W["w3_miss"] += int(bad not in ok); diag.append((len(core), len(ok)))
    out[nm] = dict(kept_mean=round(float(np.mean(kept)), 4), collateral_mean=round(float(np.mean(coll)), 4),
                   diag_core_mean=round(float(np.mean([a for a, _ in diag])), 3), diag_cands_mean=round(float(np.mean([b for _, b in diag])), 3),
                   diag_unique_share=round(float(np.mean([b == 1 for _, b in diag])), 4), n_diag=len(diag))
    print(nm, out[nm], flush=True)
  out["witness"] = W; print("WITNESS", W)
  json.dump(out, open("docs/artifacts/rel_dsl_retraction.json", "w"), indent=1)


if __name__ == "__main__":
  main()

"""Zero-GPU STACKED-CHANNELS READ (docs/V3_REL_DSL_STACKED_PREREG.md): does stacking independent redundancy channels make corrupted
gold rel-DSL graphs LOUD (detection) and NAME the culprit (localization)?

Draws are rng-identical to scripts/audit_rel_dsl_corruption.py (units, checksum var, then DROP/REWIRE/OP corruptions from the per-item
stream). The SECOND checksum var comes from a separate stream default_rng(20261215 + 7919*j + split offset), so the first stream is
untouched. Arms (REWIRE and OP; MID + DEEP):
  CK        one checksum (an intermediate stated twice)            -- banked arm, reproduced as the witness
  UNIT      generic units (static per-factor balance)              -- banked arm, reproduced as the witness
  CK2       two checksums (more of the same kind)
  CK+UNIT   one checksum + units (two different kinds)
  CK2+UNIT  both
Outcome per arm: WIPEOUT if any channel proves a violation (a factor unbalanced, or a checked factor violated during propagation with
the arm's extra givens), else the propagation's STALL / SILENT / BENIGN.
SUSPECTS (no oracle) for every WIPEOUT: the rel factors c such that the graph with c removed is consistent under the arm (no violation in
a full stream with the arm's extra givens; if UNIT in arm, every remaining factor balanced). Unique = exactly one suspect. W3: the
corrupted factor is always a suspect (removing it leaves a sub-graph of gold, which holds at gold values and balances).
Usage: WITNESS_ONLY=1 python scripts/audit_rel_dsl_stacked.py  (prints only the banked-arm reproduction)
       python scripts/audit_rel_dsl_stacked.py -> docs/artifacts/rel_dsl_stacked.json"""
import sys, os, json
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from mycelium import rel_dsl as RD
import audit_rel_dsl_corruption as C
import audit_rel_dsl_retraction as R

ARMS = ("CK", "UNIT", "CK2", "CK+UNIT", "CK2+UNIT")


def extras_of(arm, ck, ck2, gv):
  ex = []
  if arm.startswith("CK2"): ex = [(v, gv[v]) for v in (ck, ck2) if v is not None]
  elif arm.startswith("CK"): ex = [(ck, gv[ck])] if ck is not None else []
  return ex


def run(facs, query, ex):
  """Propagation with several extra givens. -> dict(q, bad) like C.propagate (bad = violated factor id, -1 = given clash)."""
  from fractions import Fraction
  val = {}
  for f in facs:
    if f["ftype"] == "given": val[f["var"]] = Fraction(f["value"])
  for v, x in ex:
    if v in val and val[v] != x: return dict(q=None, bad=-1)
    val[v] = x
  rel = [i for i, f in enumerate(facs) if f["ftype"] == "rel"]; done = set(); changed = True
  while changed:
    changed = False
    for i in rel:
      if i in done: continue
      f = facs[i]; vs = RD.fvars(f); unk = [u for u in set(vs) if u not in val]
      if not unk:
        done.add(i)
        if not C.holds(f, val): return dict(q=val.get(query), bad=i)
        continue
      if len(unk) == 1:
        x = RD.solve_for(f, unk[0], val)
        if x is None: continue
        val[unk[0]] = x; done.add(i); changed = True
  return dict(q=val.get(query), bad=None)


def consistent(facs, ex, U, use_units):
  if use_units and not all(C.balanced(f, U) for f in facs): return False
  return run(facs, None, ex)["bad"] is None             # run() closes every closable factor unless it stops on a violation


def main():
  wit_only = os.environ.get("WITNESS_ONLY") == "1"
  tr, sh, mid, deep = RD.load_depth2(0.03125); out = {}; W = dict(w3_miss=0, n_conf=0)
  banked = json.load(open("docs/artifacts/rel_dsl_corruption.json"))
  for nm, S in (("mid", mid), ("deep", deep)):
    off = 0 if nm == "mid" else 10 ** 6
    T = {f"{k}/{a}": dict(WIPEOUT=0, STALL=0, SILENT=0, BENIGN=0) for k in ("REWIRE", "OP") for a in ARMS}
    D = {f"{k}/{a}": [] for k in ("REWIRE", "OP") for a in ARMS}
    for j, t in enumerate(S):
      gv = C.gold_values(t); rng = np.random.default_rng(20261214 + 7919 * j + off)
      U, _ = C.units(t, rng); cands = [v for v in t["der"] if v != t["query"]]; ck = int(rng.choice(cands)) if cands else None
      rng2 = np.random.default_rng(20261215 + 7919 * j + off); c2 = [v for v in cands if v != ck]
      ck2 = int(rng2.choice(c2)) if c2 else None
      for kind in ("DROP", "REWIRE", "OP"):
        facs, bad = C.corrupt(t, kind, rng)
        if kind == "DROP": continue
        rel = [i for i, f in enumerate(facs) if f["ftype"] == "rel"]
        for arm in ARMS:
          uu = arm.endswith("UNIT"); ex = extras_of(arm, ck, ck2, gv)
          if arm == "UNIT":
            r = run(facs, t["query"], []); oc = "WIPEOUT" if not C.balanced(facs[bad], U) else C.classify(dict(r, core=None), t["gold"])
          else:
            r = run(facs, t["query"], ex); oc = C.classify(dict(r, core=None), t["gold"])
            if uu and not all(C.balanced(facs[i], U) for i in rel): oc = "WIPEOUT"
          T[f"{kind}/{arm}"][oc] += 1
          if oc == "WIPEOUT" and not wit_only:
            sus = [c for c in rel if consistent([g for k_, g in enumerate(facs) if k_ != c], ex if arm != "UNIT" else [], U, uu)]
            W["n_conf"] += 1; W["w3_miss"] += int(bad not in sus); D[f"{kind}/{arm}"].append(len(sus))
    def sil(v):
      h = v["WIPEOUT"] + v["STALL"] + v["SILENT"]; return round(v["SILENT"] / h, 4) if h else None
    rep = {k: T[k] == banked[nm]["table"][k.replace("CK/", "CHECKSUM/").replace("/CK", "/CHECKSUM")]
           for k in T if k.split("/")[1] in ("CK", "UNIT")}
    print(nm, "WITNESS banked-arm reproduction", rep, flush=True)
    if wit_only: continue
    out[nm] = dict(table=T, silent={k: sil(v) for k, v in T.items()},
                   suspects_mean={k: round(float(np.mean(v)), 3) if v else None for k, v in D.items()},
                   unique_share={k: round(float(np.mean([x == 1 for x in v])), 4) if v else None for k, v in D.items()},
                   n_conf={k: len(v) for k, v in D.items()}, witness_rep=rep)
    for k in T: print(nm, f"{k:15s}", T[k], "silent", out[nm]["silent"][k], "suspects", out[nm]["suspects_mean"][k],
                      "unique", out[nm]["unique_share"][k], flush=True)
  if wit_only: return
  out["witness"] = W; print("WITNESS", W)
  json.dump(out, open("docs/artifacts/rel_dsl_stacked.json", "w"), indent=1)


if __name__ == "__main__":
  main()

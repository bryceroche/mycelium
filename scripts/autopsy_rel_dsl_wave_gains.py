"""Zero-GPU autopsy of form 5's shallow gains (docs/V3_REL_DSL_WAVE_PREREG.md §5 'Open'). Replays the scorer's exact batching (same symbol
draws; asserted equal to the run's saved per-item grades), then for every var whose committed pick differs between WAVE and WAVENW traces
the pick per breath up to its commit: STABLE (pointed at the winning factor from breath 0) = anticipation; SWITCHED = trial and error.
Also: was the winning factor already READY at breath 0 (no propagation needed), and is it the result factor?"""
import os, sys, json
os.environ["RD_FORM"] = "WAVE"; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
S = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125)))
def logits(form, seed, its):
  M.FORM = form; M.NOWAVES = form == "WAVENW"; Pd0 = M.init_params(seed)
  Z = np.load(f".cache/rel_dsl_PURE_{form}_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(Pd0); Pd = {k: Tensor(Z[k]) for k in Pd0}
  rng = np.random.default_rng(10_000); prng = np.random.default_rng(seed + 1); L, A = [], []
  for s0 in range(0, len(its), M.EVAL_B):
    ch = its[s0:s0 + M.EVAL_B]; full = ch + [ch[k % len(ch)] for k in range(M.EVAL_B - len(ch))]
    arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = M.extras(arrs, prng); bt, idt = M.tens(arrs, ids)
    L.append(M.forward(Pd, bt, idt, Pi, Pm).numpy()[:len(ch)]); A.append([a[:len(ch)] for a in arrs])
  return np.concatenate(L), [np.concatenate([a[k] for a in A]) for k in range(10)]
out = {}
for split in ("shallow", "deep"):
  its = S[split]; nw, arrs = logits("WAVENW", 0, its); runs = {"nw": json.load(open(".cache/rel_dsl_PURE_WAVENW_depth2c0.03125_s0.json"))}
  ok_nw = np.array([RD.execute(t["facs"], {v: int(nw[k, -1, v].argmax()) for v in t["der"]}, t["query"]) == t["gold"] for k, t in enumerate(its)])
  print(split, "control replay == saved grades:", bool((ok_nw == np.array(runs["nw"][f"{split}_per"], bool)).all()))
  for seed in (0, 1):
    wv, _ = logits("WAVE", seed, its); saved = np.array(json.load(open(f".cache/rel_dsl_PURE_WAVE_depth2c0.03125_s{seed}.json"))[f"{split}_per"], bool)
    ok = np.array([RD.execute(t["facs"], {v: int(wv[k, -1, v].argmax()) for v in t["der"]}, t["query"]) == t["gold"] for k, t in enumerate(its)])
    print(f"  WAVE s{seed} replay == saved grades:", bool((ok == saved).all()))
    rows = []
    for k in np.nonzero(ok != ok_nw)[0]:
      t = its[k]; inc = (arrs[4][k] + arrs[5][k] + arrs[6][k]) > 0
      for v in t["der"]:
        fw, fn = int(wv[k, -1, v].argmax()), int(nw[k, -1, v].argmax())
        if fw == fn: continue
        seq = [int(wv[k, b, v].argmax()) for b in range(M.NB)]
        commit_b = next((b for b in range(M.NB) if all(int(wv[k, bb, v].argmax()) == fw for bb in range(b, M.NB))), M.NB - 1)
        known0 = {t2["var"] for t2 in t["facs"] if t2["ftype"] == "given"}
        rows.append(dict(item=int(k), depth=t["depth"], gained=bool(ok[k]), var=int(v), wave=fw, ctrl=fn, wave_is_result=t["facs"][fw].get("result") == v,
                         wave_in_ok=fw in t["ok"][v], ctrl_in_ok=fn in t["ok"][v], picks=seq, settled_at=commit_b,
                         stable_from_b0=all(s == fw for s in seq[:commit_b + 1]),
                         ready_at_b0=all(u in known0 for u in np.nonzero(inc[fw])[0] if u != v)))
    out[f"{split}_s{seed}"] = rows; g = [r for r in rows if r["gained"]]; l = [r for r in rows if not r["gained"]]
    for name, rr in (("GAINED", g), ("LOST", l)):
      if not rr: continue
      f = lambda key: sum(r[key] for r in rr)
      print(f"  {name} vars {len(rr)} (items {len({r['item'] for r in rr})}): stable_from_b0 {f('stable_from_b0')} | wave pick in ok {f('wave_in_ok')} vs ctrl {f('ctrl_in_ok')} | "
            f"wave pick = result factor {f('wave_is_result')} | wave pick ready at b0 {f('ready_at_b0')} | settled breath {sorted(r['settled_at'] for r in rr)}")
json.dump(out, open("docs/artifacts/rel_dsl_wave_gain_autopsy.json", "w"), indent=1)

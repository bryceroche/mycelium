"""Zero-GPU INV+alt autopsy (form 8 follow-up; form 9's RN-3). Each derived deep var is classed by its (unique) gold factor:
RES (v is the result of its gold factor, and of no other) / RES+alt / INV (v is solved inversely; it is nobody's result) /
INV+alt (v is solved inversely but IS the result of some other factor: the trap a result-role prior walks into).
Per class: the share stuck at the last breath with a non-gold pick. Writes docs/artifacts/rel_dsl_invalt_<FORM>.json. Usage: ... FORM seeds"""
import os, sys, json
FORM = sys.argv[1]; os.environ["RD_FORM"] = FORM; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
deep = RD.load_depth2(0.03125)[3]; out = {}
def cat(t, v):
  f = t["facs"][t["ok"][v][0]]; nres = sum(1 for g in t["facs"] if g["ftype"] == "rel" and g["result"] == v)
  if f["result"] == v: return "RES" if nres == 1 else "RES+alt"
  return "INV" if nres == 0 else "INV+alt"
for seed in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,1").split(",")]:
  P0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_{FORM}_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(P0)
  Pd = {k: Tensor(Z[k]) for k in P0}; rng = np.random.default_rng(10_000); prng = np.random.default_rng(seed + 1); base, bad = {}, {}
  for s0 in range(0, len(deep), M.EVAL_B):
    ch = deep[s0:s0 + M.EVAL_B]; full = ch + [ch[k % len(ch)] for k in range(M.EVAL_B - len(ch))]
    arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = M.extras(arrs, prng); bt, idt = M.tens(arrs, ids)
    lg = M.forward(Pd, bt, idt, Pi, Pm).numpy()[:len(ch)]; tg = arrs[8]
    fro = np.isclose(lg.max(-1), 0.0) & (np.sort(lg, -1)[..., -2] <= -1e3 + 1)
    for i, t in enumerate(ch):
      pick = lg[i, -1].argmax(-1)
      for v in t["der"]:
        k = cat(t, v); base[k] = base.get(k, 0) + 1
        if not fro[i, -1, v] and not tg[i, v, pick[v]]: bad[k] = bad.get(k, 0) + 1
  out[f"s{seed}"] = dict(n=base, stuck_wrong=bad, rate={k: round(bad.get(k, 0) / base[k], 4) for k in base}); print(FORM, f"s{seed}", out[f"s{seed}"], flush=True)
json.dump(out, open(f"docs/artifacts/rel_dsl_invalt_{FORM}.json", "w"), indent=1)

"""Zero-GPU FIXED-POINT READ (docs/V3_REL_DSL_REDUNDANCY_PREREG.md part B): run NOBIAS checkpoints for NBRUN breaths while holding the band
schedule of an NB-S run (n_bands_seen clamped at S; prime stamps depend on the breath index only, so breaths 1..S reproduce the NB-S run
exactly). Per item per breath: the stuck count (derived vars not yet committed, the autopsy's rule) and the STATE DELTA of its stuck vars
(RMS over planes of |z_b - z_{b-1}|, mean over the item's stuck vars entering breath b; z = the var state bus_breath returns).
Once the bands are settled and no var commits, the breath map is autonomous (deterministic in z alone): a state that stops moving, or
returns to itself, can never commit again (a fixed point / cycle = a deadlock PROOF up to float tolerance). Usage:
RD_NB=40 python scripts/audit_rel_dsl_fixedpoint.py S seeds -> docs/artifacts/rel_dsl_fixedpoint_S<S>_NB<NBRUN>.json"""
import os, sys, json
os.environ["RD_FORM"] = "NOBIAS"; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
assert M.COMMIT and M.BUS
S_ = int(sys.argv[1]); seeds = [int(x) for x in sys.argv[2].split(",")]
M.n_bands_seen = lambda b: 1 + (3 * min(b, S_ - 1)) // S_
REC = []
_bb = M.bus_breath
def rec_bus(*a, **k):
  lg, (zr, zi) = _bb(*a, **k); zr, zi = zr.realize(), zi.realize(); REC.append((zr, zi)); return lg, (zr, zi)
M.bus_breath = rec_bus
SPL = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125))); out = {}
for seed in seeds:
  Pd0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_NOBIAS_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(Pd0)
  Pd = {k: Tensor(Z[k]) for k in Pd0}
  for n in ("shallow", "mid", "deep"):
    its = SPL[n]; rng = np.random.default_rng(10_000); prng = np.random.default_rng(seed + 1); items = []
    for s0 in range(0, len(its), M.EVAL_B):
      ch = its[s0:s0 + M.EVAL_B]; full = ch + [ch[k % len(ch)] for k in range(M.EVAL_B - len(ch))]
      arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = M.extras(arrs, prng); bt, idt = M.tens(arrs, ids)
      REC.clear(); lg = M.forward(Pd, bt, idt, Pi, Pm).numpy()[:len(ch)]; k_ = len(ch)
      zs = np.stack([(zr.numpy()[:k_] + 1j * zi.numpy()[:k_]).astype(np.complex64) for zr, zi in REC], 1)             # (B, NB, V, P) state after breath b
      dv = arrs[9][:k_]
      fro = np.isclose(lg.max(-1), 0.0) & (np.sort(lg, -1)[..., -2] <= -1e3 + 1)                # (B, NB, V): committed before breath b
      ok = RD.score_plans(ch, lg[:, -1])
      for i, t in enumerate(ch):
        stuck = [int((dv[i] & ~fro[i, b]).sum()) for b in range(M.NB)]
        dl = [None]
        for b in range(1, M.NB):
          sv = dv[i] & ~fro[i, b]
          dl.append(float(np.sqrt((np.abs(zs[i, b] - zs[i, b - 1]) ** 2).mean(-1))[sv].mean()) if sv.any() else None)
        items.append(dict(idx=s0 + i, depth=t["depth"], ok=bool(ok[i]), stuck=stuck, delta=dl))
    out[f"s{seed}_{n}"] = items
    print(f"S{S_} NB{M.NB} s{seed} {n}: acc {np.mean([x['ok'] for x in items]):.4f} stuck_by_breath",
          [int(sum(x["stuck"][b] for x in items)) for b in range(M.NB)], flush=True)
json.dump(out, open(f"docs/artifacts/rel_dsl_fixedpoint_S{S_}_NB{M.NB}.json", "w"))

"""Zero-GPU RED-BLACK STATE SCHEDULE probe (docs/V3_REL_DSL_WEAVE_PREREG.md part A). Inference-only on banked checkpoints.
SCHED=sync: the trained schedule (every var state replaced every breath). SCHED=rb: breath 0 updates every var; from breath 1 a var takes its
new state only on breaths where (v + b) % 2 == 0, else it keeps its previous state (half the vars move per breath, alternating: the
checkerboard of BP message scheduling, aimed at the symmetric 2-cycle claims of form 8). The commit / fire rule is unchanged.
Usage: SCHED=rb RD_NB=n python scripts/audit_rel_dsl_parity.py FORM seeds -> docs/artifacts/rel_dsl_parity_<FORM>_<SCHED>_NB<n>.json"""
import os, sys, json
FORM = sys.argv[1]; os.environ["RD_FORM"] = FORM; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
assert M.COMMIT and M.BUS
SCHED = os.environ.get("SCHED", "sync"); assert SCHED in ("sync", "rb")
ST = dict(b=0, prev=None)
_bb = M.bus_breath
def sched_bus(*a, **k):
  lg, (zr, zi) = _bb(*a, **k); b = ST["b"]; ST["b"] += 1
  if SCHED == "rb" and b > 0:
    V = zr.shape[1]; m = Tensor(((np.arange(V) + b) % 2 == 0).astype(np.float32).reshape(1, V, 1))
    pr, pi = ST["prev"]; zr, zi = m * zr + (1 - m) * pr, m * zi + (1 - m) * pi
  zr, zi = zr.realize(), zi.realize(); ST["prev"] = (zr, zi); return lg, (zr, zi)
M.bus_breath = sched_bus
SPL = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125))); out = {}
for seed in [int(x) for x in sys.argv[2].split(",")]:
  Pd0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_{FORM}_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(Pd0)
  Pd = {k: Tensor(Z[k]) for k in Pd0}
  for n in ("train", "deep"):
    its = SPL[n]; rng = np.random.default_rng(10_000); prng = np.random.default_rng(seed + 1); ok = []; STALL = np.zeros(M.NB)
    for s0 in range(0, len(its), M.EVAL_B):
      ch = its[s0:s0 + M.EVAL_B]; full = ch + [ch[k % len(ch)] for k in range(M.EVAL_B - len(ch))]
      arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = M.extras(arrs, prng); bt, idt = M.tens(arrs, ids)
      ST["b"] = 0; ST["prev"] = None; lg = M.forward(Pd, bt, idt, Pi, Pm).numpy()[:len(ch)]
      fro = np.isclose(lg.max(-1), 0.0) & (np.sort(lg, -1)[..., -2] <= -1e3 + 1); dv = arrs[9][:len(ch)]
      for b in range(M.NB): STALL[b] += (dv & ~fro[:, b]).sum()
      ok += RD.score_plans(ch, lg[:, -1])
    out[f"s{seed}_{n}"] = dict(acc=round(float(np.mean(ok)), 4), stuck_by_breath=[int(x) for x in STALL])
    print(FORM, SCHED, f"NB{M.NB}", f"s{seed}", n, out[f"s{seed}_{n}"], flush=True)
json.dump(out, open(f"docs/artifacts/rel_dsl_parity_{FORM}_{SCHED}_NB{M.NB}.json", "w"), indent=1)

"""Zero-GPU autopsy (2026-12-13): per-breath execution on every split, and a COMMIT-AT-FIRE readout (a var's pick frozen at the breath
the notebook fired it; the forward's own fire rule, replayed in numpy from the logits). Diagnostic only: the pinned bars read breath 9."""
import os, sys, json
os.environ.setdefault("RD_FORM", "BUS"); sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
S = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125))); out = {}
def committed(lg_k, arr_k, t):
  vf, inc = arr_k[0], (arr_k[4] + arr_k[5] + arr_k[6]) > 0; known = (vf % 2 == 1).copy(); plan = {}
  for b in range(lg_k.shape[0]):
    ch = lg_k[b].argmax(-1); newly = []
    for v in t["der"]:
      if known[v]: continue
      others = [u for u in np.nonzero(inc[ch[v]])[0] if u != v]
      if all(known[u] for u in others): newly.append(v); plan[v] = int(ch[v])
    for v in newly: known[v] = True
  for v in t["der"]: plan.setdefault(v, int(lg_k[-1, v].argmax()))
  return plan
def run_arm(form, seed, src, splits):
  M.FORM = form; M.BUS = form == "BUS"; M.READY = M.ROLES = True; Pd0 = M.init_params(seed)
  if src == "ckpt":
    tag = f"PURE_{form}_depth2c0.03125_s{seed}"; Z = np.load(f".cache/rel_dsl_{tag}_P.npz")
    assert set(Z.files) == set(Pd0), "ckpt key mismatch"; Pd = {k: Tensor(Z[k]) for k in Pd0}
  else: tag = f"INIT_{form}_s{seed}"; Pd = Pd0                      # control: untrained weights, same readout
  res = {}
  for n in splits:
    its = S[n]; rng = np.random.default_rng(10_000 + seed); per_b = np.zeros(M.NB); com = 0; rnd = 0; prng = np.random.default_rng(7)
    for s0 in range(0, len(its), 256):
      ch_ = its[s0:s0 + 256]; arrs, ids = RD.batch(ch_, rng, fixed=True); Pi, Pm = M.extras(arrs, np.random.default_rng(1)); bt, idt = M.tens(arrs, ids)
      lg = M.forward(Pd, bt, idt, Pi, Pm).numpy(); pm = arrs[7]
      for k, t in enumerate(ch_):
        for b in range(M.NB): per_b[b] += RD.execute(t["facs"], {v: int(lg[k, b, v].argmax()) for v in t["der"]}, t["query"]) == t["gold"]
        com += RD.execute(t["facs"], committed(lg[k], [a[k] for a in arrs], t), t["query"]) == t["gold"]
        rl = np.where(pm[k][None], prng.random(lg[k].shape), -1.0)   # control: a uniformly random incident pick every breath
        rnd += RD.execute(t["facs"], committed(rl, [a[k] for a in arrs], t), t["query"]) == t["gold"]
    res[n] = dict(per_breath=[round(float(x) / len(its), 3) for x in per_b], commit=round(com / len(its), 3), random_commit=round(rnd / len(its), 3))
    print(tag, n, res[n], flush=True)
  return tag, res

if __name__ == "__main__":
  out = {}
  arms = [("READY", 0, "ckpt"), ("READY", 1, "ckpt"), ("BUS", 0, "ckpt"), ("BUS", 1, "ckpt"), ("READYNW", 0, "ckpt"), ("BUS", 0, "init")]
  for a in arms:
    tag, r = run_arm(*a, ["train", "deep"] if a[2] == "init" or a[0] == "READYNW" else list(S)); out[tag] = r
  json.dump(out, open("docs/artifacts/rel_dsl_commit_autopsy.json", "w"), indent=1)

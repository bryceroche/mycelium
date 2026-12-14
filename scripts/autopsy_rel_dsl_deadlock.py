"""Zero-GPU DEADLOCK read (form 8 follow-up): for stuck deep vars, is the last-breath pick in the gold set; does it sit in a wait-for
cycle (v waits on u ... waits on v); for READY-MISSED vars, the first breath a gold factor of v was ready. EDGE checkpoints, rng 10_000."""
import os, sys
os.environ["RD_FORM"] = "EDGE"; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
deep = RD.load_depth2(0.03125)[3]
for seed in (0, 1):
  Pd0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_EDGE_depth2c0.03125_s{seed}_P.npz"); Pd = {k: Tensor(Z[k]) for k in Pd0}
  rng = np.random.default_rng(10_000); prng = np.random.default_rng(seed + 1)
  c = dict(stuck=0, pick_gold=0, in_cycle=0, waits_on_stuck_only=0, ready_missed_pick_gold=0, ready_missed=0, readylate=[] )
  for s0 in range(0, len(deep), M.EVAL_B):
    ch = deep[s0:s0 + M.EVAL_B]; full = ch + [ch[k % len(ch)] for k in range(M.EVAL_B - len(ch))]
    arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = M.extras(arrs, prng); bt, idt = M.tens(arrs, ids)
    lg = M.forward(Pd, bt, idt, Pi, Pm).numpy()[:len(ch)]
    vf, A, Rz, Mz, pm, tg = (a[:len(ch)] for a in (arrs[0], arrs[4], arrs[5], arrs[6], arrs[7], arrs[8]))
    fro = np.isclose(lg.max(-1), 0.0) & (np.sort(lg, -1)[..., -2] <= -1e3 + 1); inc = (A + Rz + Mz) > 0
    for i, t in enumerate(ch):
      Kb = [(vf[i] % 2 == 1) | fro[i, b] for b in range(M.NB)]; K = Kb[-1]; pick = lg[i, -1].argmax(-1)
      stuck = [v for v in t["der"] if not fro[i, -1, v]]
      wait = {v: [u for u in np.nonzero(inc[i, pick[v]])[0] if u != v and not K[u]] for v in stuck}
      for v in stuck:
        c["stuck"] += 1; c["pick_gold"] += bool(tg[i, v, pick[v]])
        # cycle: follow wait-for edges from v, does it return to v?
        seen, fr = set(), list(wait[v]); cyc = False
        while fr:
          u = fr.pop()
          if u == v: cyc = True; break
          if u in seen or u not in wait: continue
          seen.add(u); fr += wait[u]
        c["in_cycle"] += cyc
        oth = (inc[i] & ~K[None, :]).sum(-1) - (inc[i, :, v] & ~K[v]); ready = pm[i, v] & (oth == 0) & tg[i, v]
        if ready.any():
          c["ready_missed"] += 1; c["ready_missed_pick_gold"] += bool(tg[i, v, pick[v]])
          # first breath at which some gold factor of v was ready
          for b in range(M.NB):
            o = (inc[i] & ~Kb[b][None, :]).sum(-1) - (inc[i, :, v] & ~Kb[b][v])
            if (pm[i, v] & (o == 0) & tg[i, v]).any(): c["readylate"].append(b); break
  rl = np.array(c.pop("readylate")); print("s", seed, c, "ready-missed: first breath gold-ready hist", np.bincount(rl, minlength=M.NB).tolist(), flush=True)

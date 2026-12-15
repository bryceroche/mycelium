"""Zero-GPU STUCK-VAR autopsy (form 8 follow-up). On a trained COMMIT-form checkpoint, at the last breath (scorer's batching, rng 10_000):
every derived var is COMMITTED-RIGHT / COMMITTED-WRONG (fired pick not in the gold set) / or STUCK (never fired). A stuck var v is
  READY-MISSED  some incident factor is ready (all its other vars known) AND in v's gold set, but v's argmax is elsewhere (a read failure)
  WRONG-READY   ready factors exist, none in the gold set (the gold route is not ready)
  STARVED       no incident factor is ready (waiting on other unknowns: a cascade)
Item level: failed items with >=1 stuck var vs failed items whose derived vars all committed (a wrong commit).
Interventions (env BANDS=sched|1|3|...): the prism band schedule at inference (trained with 1 + 3b//NB bands). Usage: python ... FORM seeds"""
import os, sys, json
FORM = sys.argv[1]; os.environ["RD_FORM"] = FORM; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
assert M.COMMIT
S = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125))); out = {}
seeds = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,1").split(",")]
modes = os.environ.get("BANDS", "sched").split(","); sched = M.n_bands_seen
for mode in modes:
  M.n_bands_seen = sched if mode == "sched" else (lambda b, k=int(mode): k)
  for seed in seeds:
    Pd0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_{FORM}_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(Pd0)
    Pd = {k: Tensor(Z[k]) for k in Pd0}
    for n in ("shallow", "deep"):
      its = S[n]; rng = np.random.default_rng(10_000); prng = np.random.default_rng(seed + 1)
      C = dict(right=0, wrong=0, ready_missed=0, wrong_ready=0, starved=0); IT = dict(n=0, fail=0, fail_stuck=0, fail_allcommitted=0); STALL = np.zeros(M.NB); RX3 = dict(flat=0, falling=0)
      for s0 in range(0, len(its), M.EVAL_B):
        ch = its[s0:s0 + M.EVAL_B]; full = ch + [ch[k % len(ch)] for k in range(M.EVAL_B - len(ch))]
        arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = M.extras(arrs, prng); bt, idt = M.tens(arrs, ids)
        lg = M.forward(Pd, bt, idt, Pi, Pm).numpy()[:len(ch)]; k_ = len(ch)
        vf, A, Rz, Mz, pm, tg, dv = (a[:k_] for a in (arrs[0], arrs[4], arrs[5], arrs[6], arrs[7], arrs[8], arrs[9]))
        fro = np.isclose(lg.max(-1), 0.0) & (np.sort(lg, -1)[..., -2] <= -1e3 + 1)        # (B, NB, V): fired before breath b
        inc = (A + Rz + Mz) > 0                                                             # (B, F, V)
        given = (vf % 2 == 1)
        for b in range(M.NB): STALL[b] += (dv & ~fro[:, b]).sum()
        K = given | fro[:, -1]                                                               # known entering the last breath
        last = lg[:, -1]; pick = last.argmax(-1)                                             # (B, V)
        ok = RD.score_plans(ch, last)
        for i, t in enumerate(ch):
          IT["n"] += 1; stuck_any = False
          for v in t["der"]:
            if fro[i, -1, v]: C["right" if tg[i, v, pick[i, v]] else "wrong"] += 1; continue
            stuck_any = True
            oth = (inc[i] & ~K[i][None, :]).sum(-1) - (inc[i, :, v] & ~K[i, v])               # other unknown vars per factor
            ready = pm[i, v] & (oth == 0)
            if (ready & tg[i, v]).any(): C["ready_missed"] += 1
            elif ready.any(): C["wrong_ready"] += 1
            else: C["starved"] += 1
          if not ok[i]:
            IT["fail"] += 1; IT["fail_stuck" if stuck_any else "fail_allcommitted"] += 1
            tail = [(dv[i] & ~fro[i, b]).sum() for b in range(M.NB - 4, M.NB)]   # this item's stuck count, last 4 breaths
            RX3["flat" if tail[0] == tail[-1] else "falling"] += 1
      tot = sum(C.values()); r = dict(vars={k: round(v / tot, 4) for k, v in C.items()}, counts=C, items=IT, acc=round(1 - IT["fail"] / IT["n"], 4),
                                      stuck_by_breath=[int(x) for x in STALL], rx3=RX3)
      out[f"{mode}_s{seed}_{n}"] = r; print(FORM, "bands", mode, f"s{seed}", n, r, flush=True)
json.dump(out, open(f"docs/artifacts/rel_dsl_stuck_{FORM}" + (f"_NB{M.NB}" if "RD_NB" in os.environ else "") + ".json", "w"), indent=1)

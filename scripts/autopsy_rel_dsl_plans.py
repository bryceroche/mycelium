"""Zero-GPU autopsy (2026-12-13): why per-var gold accuracy 0.95-0.99 but problem accuracy 0.68 on TRAIN?
(a) the trivial result plan vs the per-var gold sets t['ok']: how often is the result factor OUTSIDE ok yet the plan still executes?
(b) model plans per breath (READY s0, BUS s0; TRAIN, CPU forward): executes / all picks in ok / all-ok-but-fails (joint inconsistency)."""
import os, sys, json
os.environ.setdefault("RD_FORM", "BUS"); sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
S = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125))); out = {"trivial": {}}
for n, its in S.items():
  nv = nok = 0; ex = []; allok = []
  for t in its:
    p = RD.result_plan(t); e = RD.execute(t["facs"], p, t["query"]) == t["gold"]; ex.append(e)
    ins = [p[v] in t["ok"][v] for v in t["der"]]; nv += len(ins); nok += sum(ins); allok.append(all(ins))
  ex, allok = np.array(ex), np.array(allok)
  out["trivial"][n] = dict(exec=float(ex.mean()), var_in_ok=nok / nv, plan_all_in_ok=float(allok.mean()),
                           exec_given_not_all_ok=float(ex[~allok].mean()) if (~allok).any() else None, n_not_all_ok=int((~allok).sum()))
  print("trivial", n, out["trivial"][n])
tr = S["train"]
for form in ("READY", "BUS"):
  M.FORM = form; M.BUS = form == "BUS"; M.READY = M.ROLES = True
  tag = f"PURE_{form}_depth2c0.03125_s0"; Z = np.load(f".cache/rel_dsl_{tag}_P.npz"); Pd0 = M.init_params(0)
  assert set(Z.files) == set(Pd0), "ckpt key mismatch"; Pd = {k: Tensor(Z[k]) for k in Pd0}
  arrs, ids = RD.batch(tr, np.random.default_rng(10_000), fixed=True); Pi, Pm = M.extras(arrs, np.random.default_rng(1)); bt, idt = M.tens(arrs, ids)
  lg = M.forward(Pd, bt, idt, Pi, Pm).numpy(); rows = []
  for b in range(lg.shape[1]):
    ex, allok, nf = [], [], 0
    for k, t in enumerate(tr):
      p = {v: int(lg[k, b, v].argmax()) for v in t["der"]}; e = RD.execute(t["facs"], p, t["query"]) == t["gold"]
      a = all(p[v] in t["ok"][v] for v in t["der"]); ex.append(e); allok.append(a)
    ex, allok = np.array(ex), np.array(allok)
    rows.append(dict(breath=b, exec=float(ex.mean()), plan_all_in_ok=float(allok.mean()), allok_but_fails=int((allok & ~ex).sum()),
                     notallok_but_exec=int((~allok & ex).sum())))
  out[tag] = rows; print(tag)
  for r in rows: print("  ", r)
json.dump(out, open("docs/artifacts/rel_dsl_plan_autopsy.json", "w"), indent=1)

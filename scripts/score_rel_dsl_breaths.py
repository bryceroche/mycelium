"""Score banked PURE-form checkpoints at a breath budget set at inference (RD_NB; breaths weight-tied; the prism band schedule and the
stamp clock stretch with NB as built), ordered AND with each item's factors shuffled. Usage: RD_NB=16 python ... FORM seeds
-> docs/artifacts/rel_dsl_breaths_<FORM>_NB<nb>.json"""
import os, sys, json
FORM = sys.argv[1]; os.environ["RD_FORM"] = FORM; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
from audit_rel_dsl_factor_order import shuffled
S = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125))); dep = np.array([t["depth"] for t in S["deep"]]); out = {}
for seed in [int(x) for x in sys.argv[2].split(",")]:
  P0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_{FORM}_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(P0)
  fl = M.make_eval({k: Tensor(Z[k]) for k in P0}); r = {"NB": M.NB}
  for n in ("train", "deep"):
    a = M.score(fl, S[n], np.random.default_rng(seed + 1)); b = M.score(fl, shuffled(S[n]), np.random.default_rng(seed + 1))
    r[n] = round(float(a.mean()), 4); r[n + "_shuf"] = round(float(b.mean()), 4)
    if n == "deep": r["by_depth"] = {d: round(float(a[dep == d].mean()), 3) for d in range(5, 10)}
  out[f"s{seed}"] = r; print(FORM, f"s{seed}", r, flush=True)
json.dump(out, open(f"docs/artifacts/rel_dsl_breaths_{FORM}_NB{M.NB}_s{sys.argv[2].replace(',', '')}.json", "w"), indent=1)

"""FIXTURE AUDIT (2026-12-13, zero-GPU): the rel-DSL depth2 items list factors in solution order, so 'pick the first incident factor' is an
oracle (model-free: DEEP 0.999, MID 0.998; gold == first incident factor on 100% of deep vars). The engine is permutation-equivariant over
factors, so the order can reach a score ONLY through exact ties at argmax (first index wins), in the readout AND in the notebook's fire rule.
Test: re-score banked checkpoints on the SAME items with each item's factor list shuffled (seeded; ok remapped). Usage: python ... FORM:seeds ..."""
import os, sys, json
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np

def shuffled(items, seed=777):
  r = np.random.default_rng(seed); out = []
  for t in items:
    p = r.permutation(len(t["facs"])); inv = np.argsort(p)
    u = dict(t); u["facs"] = [t["facs"][i] for i in p]; u["ok"] = {v: [int(inv[i]) for i in L] for v, L in t["ok"].items()}; out.append(u)
  return out

if __name__ == "__main__":
  res = {}
  for spec in sys.argv[1:]:
    form, seeds = spec.split(":"); os.environ["RD_FORM"] = form
    import importlib, run_rel_dsl_pure as M; M = importlib.reload(M)
    from mycelium import rel_dsl as RD
    from tinygrad import Tensor
    S = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125)))
    for seed in map(int, seeds.split(",")):
      P0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_{form}_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(P0)
      fl = M.make_eval({k: Tensor(Z[k]) for k in P0})
      for n in ("train", "deep"):
        a = M.score(fl, S[n], np.random.default_rng(seed + 1)); b = M.score(fl, shuffled(S[n]), np.random.default_rng(seed + 1))
        res[f"{form}_s{seed}_{n}"] = dict(ordered=round(float(a.mean()), 4), shuffled=round(float(b.mean()), 4))
        print(form, f"s{seed}", n, res[f"{form}_s{seed}_{n}"], flush=True)
  json.dump(res, open("docs/artifacts/rel_dsl_factor_order_audit_" + "_".join(s.split(":")[0] for s in sys.argv[1:]) + ".json", "w"), indent=1)

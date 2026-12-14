"""Audit the TGNOTEBOOK parity comparator (old harness scripts/rel_dsl_tg.py @ c8919a37, flags off) for the factor-order leak and the
breath budget. Run from a worktree at c8919a37 (/home/bryce/mycelium-runs/prebt, .cache files symlinked) with PYTHONPATH=<wt>/scripts:<wt>
and RD_ARM=NOTEBOOK RD_COV=0.03125 RD_SPLIT=depth2 RD_NB=<breaths>; the frozen T6 buffers bst/kst are rebuilt for NB (exact at NB 10)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rel_dsl_tg as TG
from tinygrad import Tensor
def shuffled(items, seed=777):
  r = np.random.default_rng(seed); out = []
  for t in items:
    p = r.permutation(len(t["facs"])); inv = np.argsort(p)
    u = dict(t); u["facs"] = [t["facs"][i] for i in p]; u["ok"] = {v: [int(inv[i]) for i in L] for v, L in t["ok"].items()}; out.append(u)
  return out
train, shallow, mid, deep = TG.RO.load_depth(); dep = np.array([t["depth"] for t in deep]); res = {}
for seed in (0, 1):
  Z = np.load(f".cache/rel_dsl_TGNOTEBOOK_depth2c0.03125_s{seed}_P.npz"); P = {k: Tensor(Z[k]) for k in Z.files}
  from mycelium import rotor_clock as CK                       # frozen T6 buffers rebuilt for this NB (exact at NB 10: max |d| 0.0)
  for nm, n in (("bst", TG.NB), ("kst", TG.NB + 1)):
    ph = np.stack([CK.t6_phases(b, 6) for b in range(n)]); m = np.concatenate([np.cos(ph), np.sin(ph)], -1).astype(np.float32)
    if n == Z[nm].shape[0]: assert np.abs(m - Z[nm]).max() == 0.0
    P[nm] = Tensor(m)
  if seed == 0 and TG.NB == 10:
    a = TG.tg_score(P, deep, False); print(f"replay s0 DEEP {a.mean():.4f} (banked 0.9534)", flush=True)
  a = TG.tg_score(P, deep, False); b = TG.tg_score(P, shuffled(deep), False); tr = TG.tg_score(P, train, False); trs = TG.tg_score(P, shuffled(train), False)
  r = dict(NB=TG.NB, train=round(float(tr.mean()), 4), train_shuf=round(float(trs.mean()), 4), deep=round(float(a.mean()), 4), deep_shuf=round(float(b.mean()), 4),
           by_depth_shuf={d: round(float(b[dep == d].mean()), 3) for d in range(5, 10)})
  res[f"s{seed}"] = r; print("TGNOTEBOOK", f"s{seed}", r, flush=True)
json.dump(res, open(f"docs/artifacts/rel_dsl_tgnotebook_audit_NB{TG.NB}.json", "w"), indent=1)

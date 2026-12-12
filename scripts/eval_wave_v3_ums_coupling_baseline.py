"""Baseline for the silhouette registration (Claude, 2026-12-12; zero GPU, banked S3 preds only).
Paired item-bootstrap CI of the k=0 U x M coupling: within-model OR, cross-model OR, and their ratio (the
model-owned share). Also P(M | U=1) per arm. Writes docs/artifacts/wave_v3_ums_coupling_baseline.json."""
import json, sys, math
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from eval_wave_v3_step3_ums_8cell import _match_step
from mycelium.wave_v3.gsm8k_mining import load_gsmb_splits

sp = load_gsmb_splits(); test = sp["TEST"] if isinstance(sp, dict) else sp.TEST
ARMS = ["S3_Ctrl_seed2026", "S3_Ctrl_seed2027", "S3_A_seed2026", "S3_A_seed2027"]

def k0(arm):
  P = json.load(open(f"results/wave_v3_step3_{arm}.json"))["test_preds"]
  assert len(P) == len(test), (arm, len(P), len(test))
  U, M = np.full(len(test), -1), np.full(len(test), -1)
  for i, (pr, g) in enumerate(zip(P, test)):
    if pr["prog"]:
      u, m = _match_step(pr["prog"][0], g["prog"][0])[:2]; U[i], M[i] = int(u), int(m)
  return U, M

D = {a: k0(a) for a in ARMS}
WITHIN = [(a, a) for a in ARMS]
CROSS = [("S3_Ctrl_seed2026", "S3_Ctrl_seed2027"), ("S3_Ctrl_seed2027", "S3_Ctrl_seed2026"),
         ("S3_A_seed2026", "S3_Ctrl_seed2027"), ("S3_Ctrl_seed2026", "S3_A_seed2027"),
         ("S3_A_seed2026", "S3_A_seed2027"), ("S3_A_seed2027", "S3_A_seed2026")]

def log_or(u, m):
  ok = (u >= 0) & (m >= 0); u, m = u[ok], m[ok]
  a = np.sum((u == 1) & (m == 1)); b = np.sum((u == 1) & (m == 0)); c = np.sum((u == 0) & (m == 1)); d = np.sum((u == 0) & (m == 0))
  if min(a, b, c, d) == 0: a, b, c, d = a + .5, b + .5, c + .5, d + .5
  return math.log(a * d / (b * c))

def pm_u1(u, m):
  ok = (u == 1) & (m >= 0); return float(np.mean(m[ok] == 1))

def stats(idx):
  w = np.mean([log_or(D[x][0][idx], D[y][1][idx]) for x, y in WITHIN])
  c = np.mean([log_or(D[x][0][idx], D[y][1][idx]) for x, y in CROSS])
  return w, c, w - c

n = len(test); rng = np.random.default_rng(20261212)
point = stats(np.arange(n))
boot = np.array([stats(rng.integers(0, n, n)) for _ in range(2000)])
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
out = {"fixture": "GSM8K TEST k=0 steps", "n_items": n, "n_boot": 2000, "seed": 20261212,
       "within_or_pooled": math.exp(point[0]), "within_or_ci": [math.exp(lo[0]), math.exp(hi[0])],
       "cross_or_pooled": math.exp(point[1]), "cross_or_ci": [math.exp(lo[1]), math.exp(hi[1])],
       "ratio_within_over_cross": math.exp(point[2]), "ratio_ci": [math.exp(lo[2]), math.exp(hi[2])],
       "se_log_ratio": float(np.std(boot[:, 2])),
       "pm_given_u1": {a: pm_u1(*D[a]) for a in ARMS},
       "pairs": {"within": WITHIN, "cross": CROSS}}
json.dump(out, open("docs/artifacts/wave_v3_ums_coupling_baseline.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "pairs"}, indent=1))

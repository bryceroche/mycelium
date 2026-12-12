"""Verdict for docs/V3_SILHOUETTE_PREREG.md (bars SIL-B1..B4 exactly as pinned 2026-12-12). Zero GPU: reads saved TEST preds.
Writes docs/artifacts/wave_v3_silhouette_verdict.json."""
import json, sys, math
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from eval_wave_v3_step3_ums_8cell import _match_step
from mycelium.wave_v3.gsm8k_mining import load_gsmb_splits

sp = load_gsmb_splits(); test = sp["TEST"] if isinstance(sp, dict) else sp.TEST
def load(arm):
  return json.load(open(f"results/wave_v3_step3_{arm}.json"))
def k0(d):
  P = d["test_preds"]; assert len(P) == len(test)
  U, M = np.full(len(test), -1), np.full(len(test), -1)
  for i, (pr, g) in enumerate(zip(P, test)):
    if pr["prog"]: U[i], M[i] = _match_step(pr["prog"][0], g["prog"][0])
  return U, M
def log_or(u, m):
  ok = (u >= 0) & (m >= 0); u, m = u[ok], m[ok]
  a = np.sum((u == 1) & (m == 1)); b = np.sum((u == 1) & (m == 0)); c = np.sum((u == 0) & (m == 1)); d = np.sum((u == 0) & (m == 0))
  if min(a, b, c, d) == 0: a, b, c, d = a + .5, b + .5, c + .5, d + .5
  return math.log(a * d / (b * c))
def pm_u1(u, m): ok = (u == 1) & (m >= 0); return float(np.mean(m[ok] == 1))

R = {a: load(a) for a in ["S3_Ctrl_seed2026", "S3_Ctrl_seed2027", "S3_Sil_seed2026", "S3_Sil_seed2027", "S3_SilP_seed2026"]}
K = {a: k0(d) for a, d in R.items()}
def log_ratio(x, y, idx):  # arm's two within pairs minus its two cross pairs
  w = (log_or(K[x][0][idx], K[x][1][idx]) + log_or(K[y][0][idx], K[y][1][idx])) / 2
  c = (log_or(K[x][0][idx], K[y][1][idx]) + log_or(K[y][0][idx], K[x][1][idx])) / 2
  return w - c
C, S = ("S3_Ctrl_seed2026", "S3_Ctrl_seed2027"), ("S3_Sil_seed2026", "S3_Sil_seed2027")
n = len(test); allidx = np.arange(n)
lr_c, lr_s = log_ratio(*C, allidx), log_ratio(*S, allidx)
rng = np.random.default_rng(20261212); deltas = []
for _ in range(2000):
  idx = rng.integers(0, n, n); deltas.append(log_ratio(*S, idx) - log_ratio(*C, idx))
d_lo, d_hi = np.percentile(deltas, [2.5, 97.5])
pm = {a: pm_u1(*K[a]) for a in R}
met = {a: {k: R[a]["splits"]["TEST"][k] for k in ("step_op", "step_ptr", "step_all", "ans")} for a in R}
mean = lambda arms, f: float(np.mean([f(a) for a in arms]))
pmC, pmS = mean(C, lambda a: pm[a]), mean(S, lambda a: pm[a])
B1 = math.exp(lr_s) >= 1.60 and d_lo > 0
B2 = (pmS - pmC) >= 0.040 and all(pm[a] > pmC for a in S)
B3 = mean(S, lambda a: met[a]["step_all"]) >= mean(C, lambda a: met[a]["step_all"]) - 0.010 and \
     mean(S, lambda a: met[a]["step_ptr"]) >= mean(C, lambda a: met[a]["step_ptr"]) - 0.010
B4 = (pm["S3_Sil_seed2026"] - pm["S3_SilP_seed2026"]) >= 0.030
out = {"ratio_ctrl": math.exp(lr_c), "ratio_sil": math.exp(lr_s), "delta_log": lr_s - lr_c, "delta_ci95": [float(d_lo), float(d_hi)],
       "pm_given_u1": pm, "pm_mean_ctrl": pmC, "pm_mean_sil": pmS, "pm_diff": pmS - pmC,
       "pm_given_u0": {a: float(np.mean(K[a][1][K[a][0] == 0] == 1)) for a in R},
       "within_or": {a: math.exp(log_or(*K[a])) for a in R},
       "test_metrics": met,
       "bars": {"SIL-B1": bool(B1), "SIL-B2": bool(B2), "SIL-B3": bool(B3), "SIL-B4": bool(B4)},
       "claim_shared_cause_helps": bool(B1 and B2 and B4 and B3)}
json.dump(out, open("docs/artifacts/wave_v3_silhouette_verdict.json", "w"), indent=1)
print(json.dumps(out, indent=1))

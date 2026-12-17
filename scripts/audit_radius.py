"""Radius read (docs/V3_PRISM_RADIUS_PREREG.md): Juliet's state score weights each mention by rho^alpha, rho = radius of its soft
notebook phasor over frozen unit leaf codes; alpha chosen on train out-of-fold ANS."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
from audit_context_headroom import tr, te
ROWS, NC = AF.ROWS, AF.NC; ALPHAS = (0, 0.5, 1, 2, 4)


def radius(Pm, codes):
  z = Pm @ codes; return np.abs(z).mean(-1) if False else np.sqrt((np.abs(z) ** 2).mean(-1))


def ans(split, off, Pm, rho, alpha):
  ok = nb = 0
  for i in split:
    if AF.JS.get(i) is None: continue
    R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(Pm[off[i]:off[i] + n], 1e-9)) * (rho[off[i]:off[i] + n] ** alpha)[:, None]
    s = lp[np.arange(n)[None, :], R].sum(-1); ok += int(str(vals[s.argmax()]) == ROWS[i]["gold"]); nb += 1
  return ok / nb


if __name__ == "__main__":
  out = {}
  for s in (5, 6):
    codes = np.exp(1j * np.random.default_rng(s + 1000).uniform(-np.pi, np.pi, (NC, 1024)))   # the run's frozen class codes
    Z = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz")
    for p in (1, 3):
      Ptr, Pte = Z[f"oof{p}"].astype(np.float64), Z[f"te{p}"].astype(np.float64)
      rtr, rte = radius(Ptr, codes), radius(Pte, codes)
      gtr = {a: ans(tr, AF.OFF_TR, Ptr, rtr, a) for a in ALPHAS}; a = max(ALPHAS, key=lambda x: (gtr[x], -x))
      ok = Pte.argmax(-1) == AF.Y_TE; q = np.quantile(rte, [0.25, 0.75])
      rec = dict(alpha=a, train_ANS={str(k): round(v, 4) for k, v in gtr.items()}, ANS=ans(te, AF.OFF_TE, Pte, rte, a),
                 ANS0=ans(te, AF.OFF_TE, Pte, rte, 0), ANS_all={str(k): round(ans(te, AF.OFF_TE, Pte, rte, k), 4) for k in ALPHAS},
                 rho_q=[round(float(x), 3) for x in np.quantile(rte, [0.05, 0.25, 0.5, 0.75, 0.95])],
                 acc_top_q=float(ok[rte >= q[1]].mean()), acc_bot_q=float(ok[rte <= q[0]].mean()))
      print(f"[rad] ps{s} pass{p} " + json.dumps(rec), flush=True); out[f"ps{s}_pass{p}"] = rec
  json.dump(out, open("docs/artifacts/prism_radius.json", "w"), indent=1)

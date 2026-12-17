"""Glare read (docs/V3_PRISM_GLARE_CANYON_PREREG.md, part 1): Juliet's state score subtracts beta * log prior(leaf) from each
mention's log p (long-tail logit adjustment); beta chosen on train out-of-fold ANS."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
from audit_context_headroom import tr, te
ROWS, NC = AF.ROWS, AF.NC; BETAS = (0, 0.1, 0.25, 0.5, 0.75, 1.0)
CNT = np.bincount(AF.Y_TR, minlength=NC).astype(np.float64)
LOGPI = np.log((CNT + 1) / (CNT.sum() + NC))


def ans(split, off, Pm, beta):
  ok = nb = 0; L = np.log(np.maximum(Pm, 1e-9)) - beta * LOGPI[None, :]
  for i in split:
    if AF.JS.get(i) is None: continue
    R, vals = AF.JS[i]; n = R.shape[1]; lp = L[off[i]:off[i] + n]
    s = lp[np.arange(n)[None, :], R].sum(-1); ok += int(str(vals[s.argmax()]) == ROWS[i]["gold"]); nb += 1
  return ok / nb


if __name__ == "__main__":
  out = {}; cte = CNT[AF.Y_TE]
  BANDS = {"lt30": cte < 30, "30_100": (cte >= 30) & (cte < 100), "ge100": cte >= 100}
  tailp = [i for i in te if AF.JS.get(i) is not None and (CNT[AF.D["r2"][i, :len(ROWS[i]["values"])]] < 100).any()]
  for s in (5, 6):
    Z = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz")
    for p in (1, 3):
      Ptr, Pte = Z[f"oof{p}"].astype(np.float64), Z[f"te{p}"].astype(np.float64)
      gtr = {b: ans(tr, AF.OFF_TR, Ptr, b) for b in BETAS}; b = max(BETAS, key=lambda x: (gtr[x], -x))
      L = np.log(np.maximum(Pte, 1e-9)) - b * LOGPI[None, :]; ok = L.argmax(-1) == AF.Y_TE; ok0 = Pte.argmax(-1) == AF.Y_TE
      rec = dict(beta=b, train_ANS={str(k): round(v, 4) for k, v in gtr.items()}, ANS=ans(te, AF.OFF_TE, Pte, b),
                 ANS0=ans(te, AF.OFF_TE, Pte, 0), ANS_all={str(k): round(ans(te, AF.OFF_TE, Pte, k), 4) for k in BETAS},
                 ANS_tail=ans(tailp, AF.OFF_TE, Pte, b), ANS_tail0=ans(tailp, AF.OFF_TE, Pte, 0),
                 fine=float(ok.mean()), fine0=float(ok0.mean()),
                 bands={k: [round(float(ok0[m].mean()), 4), round(float(ok[m].mean()), 4)] for k, m in BANDS.items()})
      print(f"[gl] ps{s} pass{p} " + json.dumps(rec), flush=True); out[f"ps{s}_pass{p}"] = rec
  for s in (5, 6):
    r = out[f"ps{s}_pass1"]; print(f"[gl] ps{s} pass1: beta {r['beta']}  ANS {r['ANS']:.4f} vs {r['ANS0']:.4f} ({r['ANS'] - r['ANS0']:+.4f})")
  json.dump(out, open("docs/artifacts/prism_glare.json", "w"), indent=1)

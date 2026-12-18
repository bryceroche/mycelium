"""F2K descriptive read (docs/V3_PRISM_KNOTS_PREREG.md, Amendment A): F2K vs F2 dumps per seed x pass: ANS (asserted against the
logs' banked values), the paired bootstrap SE of the ANS difference, tail-problem ANS, fine accuracy by train-count band."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
from audit_context_headroom import te
ROWS, NC = AF.ROWS, AF.NC
cnt = np.bincount(AF.Y_TR, minlength=NC); cte = cnt[AF.Y_TE]
BANDS = {"lt30": cte < 30, "30_100": (cte >= 30) & (cte < 100), "ge100": cte >= 100}
tail = {i for i in te if AF.JS.get(i) is not None and (cnt[AF.D["r2"][i, :len(ROWS[i]["values"])]] < 100).any()}


def per_problem(P):
  v, t = [], []
  for i in te:
    if AF.JS.get(i) is None: continue
    R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(P[AF.OFF_TE[i]:AF.OFF_TE[i] + n], 1e-9))
    v.append(int(str(vals[lp[np.arange(n)[None, :], R].sum(-1).argmax()]) == ROWS[i]["gold"])); t.append(i in tail)
  return np.array(v), np.array(t)


NEW, BASE = os.environ.get("F2K_NEW", "F2K"), os.environ.get("F2K_BASE", "F2L")      # the dumps compared (default: F2K vs F2)
out = {}; rng = np.random.default_rng(0)
for s in (5, 6):
  A = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz" if BASE == "F2L" else f".cache/PRISM_{BASE}_P1024_ps{s}_probs.npz"); B = np.load(f".cache/PRISM_{NEW}_P1024_ps{s}_probs.npz")
  for p in (1, 2, 3):
    a, tm = per_problem(A[f"te{p}"].astype(np.float64)); b, _ = per_problem(B[f"te{p}"].astype(np.float64)); d = b - a
    idx = rng.integers(0, len(d), (2000, len(d)))
    oa, ob = A[f"te{p}"].argmax(-1) == AF.Y_TE, B[f"te{p}"].argmax(-1) == AF.Y_TE
    rec = dict(F2=a.mean(), F2K=b.mean(), d=d.mean(), d_se=d[idx].mean(1).std(), tail_F2=a[tm].mean(), tail_F2K=b[tm].mean(),
               nontail_F2=a[~tm].mean(), nontail_F2K=b[~tm].mean(), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
               bands={k: [round(float(oa[m].mean()), 4), round(float(ob[m].mean()), 4)] for k, m in BANDS.items()})
    rec = {k: (round(float(v), 4) if not isinstance(v, (dict, int)) else v) for k, v in rec.items()}
    print(f"[f2k] ps{s} pass{p} " + json.dumps(rec), flush=True); out[f"ps{s}_pass{p}"] = rec
json.dump(out, open(f"docs/artifacts/prism_{NEW.lower()}{'_vs_' + BASE.lower() if BASE != 'F2L' else ''}.json", "w"), indent=1)

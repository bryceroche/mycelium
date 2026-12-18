"""Bind verdict read (docs/V3_PRISM_BIND_PREREG.md): F2B vs its control (F2X at C = 0.001: F2XC on seed 5, banked F2X on seed 6)
and both vs F2, per pass: ANS, paired bootstrap SE, fine accuracy."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_f2k import per_problem, AF
DUMP = {"F2": ".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz", "F2B": ".cache/PRISM_F2B_P1024_ps{s}_probs.npz",
        "CTRL": {5: ".cache/PRISM_F2XC_P1024_ps5_probs.npz", 6: ".cache/PRISM_F2X_P1024_ps6_probs.npz"}}
out = {}; rng = np.random.default_rng(0)
for s in (5, 6):
  Z = {"F2": np.load(DUMP["F2"].format(s=s)), "F2B": np.load(DUMP["F2B"].format(s=s)), "CTRL": np.load(DUMP["CTRL"][s])}
  for p in (1, 2, 3):
    v = {k: per_problem(z[f"te{p}"].astype(np.float64))[0] for k, z in Z.items()}; idx = rng.integers(0, len(v["F2"]), (2000, len(v["F2"])))
    rec = {k: float(x.mean()) for k, x in v.items()}
    rec.update({k + "_fine": float((z[f"te{p}"].argmax(-1) == AF.Y_TE).mean()) for k, z in Z.items()})
    for a, b in (("F2B", "CTRL"), ("CTRL", "F2"), ("F2B", "F2")):
      d = v[a] - v[b]; rec[f"{a}-{b}"] = [round(float(d.mean()), 4), round(float(d[idx].mean(1).std()), 4)]
    print(f"[f2b] ps{s} pass{p} " + json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in rec.items()}), flush=True)
    out[f"ps{s}_pass{p}"] = rec
json.dump(out, open("docs/artifacts/prism_f2b.json", "w"), indent=1)

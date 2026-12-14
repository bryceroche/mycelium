"""Zero-GPU ENTROPY read (Bryce 12-13: 'entropy, high to low?'). Per breath, on a trained checkpoint (scorer's exact batching, rng 10_000):
  H_fixed the same entropy on a FIXED population (vars still uncommitted at the last breath): heating vs survivorship
  H_ptr   mean pointer entropy (nats) of UNCOMMITTED derived vars over their incident factors (softmax of the trained logits)
  flips   share of uncommitted vars whose argmax pick changed since the previous breath (sloshing)
  unknown mean share of derived vars not yet committed (the notebook's entropy; falls by construction)
split by SHALLOW (depth <= 2) and DEEP (depth 5-9). Usage: RD_FORM=<form> python scripts/autopsy_rel_dsl_entropy.py <form> [seeds]"""
import os, sys, json
FORM = sys.argv[1]; os.environ["RD_FORM"] = FORM; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
S = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125))); out = {}
seeds = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,1").split(",")]
for seed in seeds:
  Pd0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_{FORM}_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(Pd0)
  Pd = {k: Tensor(Z[k]) for k in Pd0}
  for n in ("shallow", "deep"):
    its = S[n]; rng = np.random.default_rng(10_000); prng = np.random.default_rng(seed + 1); HF = np.zeros(M.NB); NF = 0; H = np.zeros(M.NB); FL = np.zeros(M.NB); UK = np.zeros(M.NB); CNT = np.zeros(M.NB); TOT = 0
    for s0 in range(0, len(its), M.EVAL_B):
      ch = its[s0:s0 + M.EVAL_B]; full = ch + [ch[k % len(ch)] for k in range(M.EVAL_B - len(ch))]
      arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = M.extras(arrs, prng); bt, idt = M.tens(arrs, ids)
      lg = M.forward(Pd, bt, idt, Pi, Pm).numpy()[:len(ch)]; pm, dv = arrs[7][:len(ch)], arrs[9][:len(ch)]
      # committed at breath b = its logits are the frozen one-hot (exactly 0 on one factor, -1e4 elsewhere) from b on; for forms without
      # COMMIT nothing is ever committed (unknown stays 1.0)
      fro = np.isclose(lg.max(-1), 0.0) & (np.sort(lg, -1)[..., -2] <= -1e3 + 1) if M.COMMIT else np.zeros(lg.shape[:3], bool)
      # (frozen logits at breath b = fired at an earlier breath: no shift needed)
      for b in range(M.NB):
        un = dv & ~fro[:, b]; x = np.where(pm, lg[:, b], -1e30); x = x - x.max(-1, keepdims=True); p = np.exp(x); p /= p.sum(-1, keepdims=True)
        h = -(np.where(p > 0, p * np.log(np.maximum(p, 1e-30)), 0)).sum(-1)
        H[b] += h[un].sum(); CNT[b] += un.sum(); UK[b] += un.sum()
        if b: FL[b] += (lg[:, b].argmax(-1) != lg[:, b - 1].argmax(-1))[un].sum()
        fixed = dv & ~fro[:, -1]; HF[b] += h[fixed].sum()                      # FIXED population: still uncommitted at the last breath
      NF += (dv & ~fro[:, -1]).sum()
      TOT += dv.sum()
    out[f"s{seed}_{n}"] = dict(H_ptr=[round(float(H[b] / max(CNT[b], 1)), 3) for b in range(M.NB)], flips=[round(float(FL[b] / max(CNT[b], 1)), 3) for b in range(M.NB)],
                               unknown=[round(float(UK[b] / TOT), 3) for b in range(M.NB)],
                               H_fixed_never_committed=[round(float(HF[b] / max(NF, 1)), 3) for b in range(M.NB)], n_never_committed=int(NF))
    print(FORM, f"s{seed}", n, out[f"s{seed}_{n}"], flush=True)
json.dump(out, open(f"docs/artifacts/rel_dsl_entropy_{FORM}.json", "w"), indent=1)

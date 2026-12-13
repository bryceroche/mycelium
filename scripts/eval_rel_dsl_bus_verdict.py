"""rel-DSL BUS form verdict (docs/V3_REL_DSL_BUS_PREREG.md §4). Reads run JSONs + checkpoints (CPU forward for the pick rates)."""
import json, os, sys
import numpy as np
os.environ["RD_FORM"] = "BUS"; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
tr, sh, mi, de = RD.load_depth2(0.03125)
NBK = [json.load(open(f".cache/rel_dsl_TGNOTEBOOK_depth2c0.03125_s{s}.json"))["deep"] for s in (0, 1)]
TRIV = json.load(open(".cache/rel_dsl_TGNOTEBOOK_depth2c0.03125_s0.json"))["result"]["deep"]
R, pick = {}, {}
for seed in (0, 1):
  tag = f"PURE_BUS_depth2c0.03125_s{seed}"; R[seed] = json.load(open(f".cache/rel_dsl_{tag}.json"))
  Z = np.load(f".cache/rel_dsl_{tag}_P.npz"); Pd = M.init_params(seed); assert set(Z.files) == set(Pd), "ckpt key mismatch"
  Pd = {k: Tensor(Z[k]) for k in Pd}
  arrs, ids = RD.batch(tr, np.random.default_rng(10_000), fixed=True); Pi, Pm = M.extras(arrs, np.random.default_rng(1)); bt, idt = M.tens(arrs, ids)
  lg = M.forward(Pd, bt, idt, Pi, Pm).numpy(); tg, dv, res = arrs[8], arrs[9], arrs[5].transpose(0, 2, 1) > 0
  oh = lambda b: np.eye(lg.shape[3], dtype=bool)[lg[:, b].argmax(-1)]
  pick[seed] = dict(result_pick=float((oh(-1) & res).any(-1)[dv].mean()), var_acc_b0=float((oh(0) & tg).any(-1)[dv].mean()),
                    var_acc_b9=float((oh(-1) & tg).any(-1)[dv].mean()))
d = [R[s]["deep"] for s in (0, 1)]; NW = json.load(open(".cache/rel_dsl_PURE_READYNW_depth2c0.03125_s0.json")); d4 = R[0]["deep"] - NW["deep"]
bars = {"RB-1": "CARRY" if all(x >= NW["deep"] + 0.020 for x in d) else "HURT" if any(x <= NW["deep"] - 0.020 for x in d) else "EQUIVALENT",
        "RB-2": all(R[s]["train"] >= 0.936 for s in (0, 1)),
        "RB-3": all(pick[s]["var_acc_b9"] >= pick[s]["var_acc_b0"] - 0.005 for s in (0, 1)),
        "RB-4": all(x >= 0.905 for x in d), "RB-5": float(np.mean(d)) >= 0.9496}
R["nowaves"] = NW
out = dict(trivial_deep=TRIV, notebook_deep=NBK, bars=bars, picks=pick,
           ready_minus_nowaves=d4, arms={R[s]["tag"]: {k: R[s][k] for k in ("params", "train", "shallow", "mid", "deep", "deep_by_depth", "curve")} for s in (0, 1, "nowaves")})
json.dump(out, open("docs/artifacts/rel_dsl_bus_verdict.json", "w"), indent=1)
for s in (0, 1): print(f"{R[s]['tag']:30s} TRAIN {R[s]['train']:.3f} SHALLOW {R[s]['shallow']:.3f} MID {R[s]['mid']:.3f} DEEP {R[s]['deep']:.3f} | {pick[s]} | " + " ".join(f"d{k} {v:.3f}" for k, v in R[s]["deep_by_depth"].items()))
print(f"NOWAVES s0 TRAIN {NW['train']:.3f} DEEP {NW['deep']:.3f} | BUS s0 - NOWAVES {d4:+.4f}")
print(f"trivial {TRIV:.3f} NOTEBOOK {NBK} ->", bars)

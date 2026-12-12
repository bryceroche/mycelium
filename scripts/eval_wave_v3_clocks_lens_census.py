"""Clocks + Lens headroom census (docs/V3_CLOCKS_LENS_PREREG.md §1): classify every wrong operand pick of banked TEST predictions."""
import json, sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from mycelium.wave_v3.gsm8k_mining import load_gsmb_splits

CLASSES = ["SWAP", "ADDRESS", "FOCUS", "NEAR", "SOURCE"]

def classify(pick, gold, other_gold, other_steps_text, sid):
  src, idx = pick
  if src != "t": return "SOURCE"
  if not gold.get("t"): return "SOURCE"
  if idx in other_gold.get("t", ()): return "SWAP"
  if idx in other_steps_text: return "ADDRESS"
  gold_sents = {sid[i] for i in gold["t"]}
  return "NEAR" if sid[idx] in gold_sents else "FOCUS"

def census(arm, test):
  d = json.load(open(f"results/wave_v3_step3_{arm}.json"))
  out = {"all": Counter(), "u1": Counter()}; n_ops = {"all": 0, "u1": 0}
  for pr, g in zip(d["test_preds"], test):
    sid = g["sid"]
    for k, (ps, gs) in enumerate(zip(pr["prog"], g["prog"])):
      u = ps[0] == gs[0]
      others = {i for j, st in enumerate(g["prog"]) if j != k for opd in (st[1], st[2]) for i in opd.get("t", ())}
      for pick, gold, og in ((ps[1], gs[1], gs[2]), (ps[2], gs[2], gs[1])):
        for key in ("all", "u1") if u else ("all",):
          n_ops[key] += 1
          if pick[1] in gold.get(pick[0], ()): continue
          out[key][classify(pick, gold, og, others, sid)] += 1
  res = {}
  for key in out:
    tot = sum(out[key].values())
    res[key] = {"n_operands": n_ops[key], "n_wrong": tot, **{c: out[key][c] / tot for c in CLASSES}}
  return res

if __name__ == "__main__":
  test = load_gsmb_splits()["TEST"]
  R = {a: census(a, test) for a in ["S3_Ctrl_seed2026", "S3_Ctrl_seed2027", "S3_A_seed2026", "S3_A_seed2027", "S3_Sil_seed2026", "S3_Sil_seed2027"]}
  json.dump(R, open("docs/artifacts/wave_v3_clocks_lens_census.json", "w"), indent=1)
  for a, r in R.items():
    for key in ("u1", "all"): print(f"{a:18s} {key:3s} wrong {r[key]['n_wrong']:4d}/{r[key]['n_operands']:4d} " + "  ".join(f"{c} {r[key][c]:.3f}" for c in CLASSES))

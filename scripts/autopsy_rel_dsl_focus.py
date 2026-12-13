"""Zero-GPU FOCUS check (the projector hypothesis; docs/V3_REL_DSL_WAVE_PREREG.md §6): is derived known-ness out of focus because the
prime stamp rotates the notebook's known code under a fixed reader? Givens carry stamp 0 (known at breath 0); a derived var carries the
stamp of its firing breath. Inference-time interventions on the trained WAVE checkpoints (scorer's exact batching, rng 10_000):
  AS-TRAINED  stamps as trained
  HOLD0       every stamp = stamp 0 (derived vars look exactly like givens through the trained reader) -> PREDICT: DEEP rises
  HOLD5       every stamp = stamp 5 (givens too)                                                      -> PREDICT: SHALLOW gains vanish
  WRITEBACK   a fired var's flag rewritten as KNOWN in the anchors (derived looks like a given to the optics) -> PREDICT: DEEP rises
  NBOFF       the notebook removed from the waves (known code phase 0, every stamp 1): if nothing moves, the score never read it
Caveat (pinned): the weights never saw these notebooks; a rise is strong evidence, a null is weak (the model may not have learned to use it)."""
import os, sys, json
os.environ["RD_FORM"] = "WAVE"; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
S = dict(zip(["train", "shallow", "mid", "deep"], RD.load_depth2(0.03125)))
SR0, SI0 = M.SR.numpy(), M.SI.numpy()
def set_stamps(mode):
  if mode == "AS-TRAINED": r, i = SR0, SI0
  elif mode == "NBOFF": r, i = np.ones_like(SR0), np.zeros_like(SI0)
  else: c = {"HOLD0": 0, "HOLD5": 5}[mode]; r, i = np.tile(SR0[c], (M.NB + 1, 1)), np.tile(SI0[c], (M.NB + 1, 1))
  M.SR, M.SI = Tensor(r.astype(np.float32)), Tensor(i.astype(np.float32))
out = {}
for seed in (0, 1):
  Pd0 = M.init_params(seed); Z = np.load(f".cache/rel_dsl_PURE_WAVE_depth2c0.03125_s{seed}_P.npz"); assert set(Z.files) == set(Pd0)
  Pd = {k: Tensor(Z[k]) for k in Pd0}; saved = json.load(open(f".cache/rel_dsl_PURE_WAVE_depth2c0.03125_s{seed}.json"))
  for mode in [m for m in os.environ.get("FOCUS_MODES", "AS-TRAINED,HOLD0,HOLD5,NBOFF,WRITEBACK").split(",")]:
    set_stamps("AS-TRAINED" if mode == "WRITEBACK" else mode); M.WRITEBACK = mode == "WRITEBACK"; row = {}
    Pd["known"] = Tensor(np.zeros_like(Z["known"])) if mode == "NBOFF" else Tensor(Z["known"])
    for n, its in S.items():
      rng = np.random.default_rng(10_000); prng = np.random.default_rng(seed + 1); ok = []
      for s0 in range(0, len(its), M.EVAL_B):
        ch = its[s0:s0 + M.EVAL_B]; full = ch + [ch[k % len(ch)] for k in range(M.EVAL_B - len(ch))]
        arrs, ids = RD.batch(full, rng, fixed=True); Pi, Pm = M.extras(arrs, prng); bt, idt = M.tens(arrs, ids)
        ok += RD.score_plans(ch, M.forward(Pd, bt, idt, Pi, Pm).numpy()[:len(ch), -1])
      row[n] = round(float(np.mean(ok)), 4)
      if mode == "AS-TRAINED": assert ok == [bool(x) for x in saved[f"{n}_per"]], f"replay != saved grades ({n})"
    out[f"s{seed}_{mode}"] = row; print(f"WAVE s{seed} {mode:10s}", row, flush=True)
prev = json.load(open("docs/artifacts/rel_dsl_focus_check.json")) if os.path.exists("docs/artifacts/rel_dsl_focus_check.json") else {}
prev.update(out); json.dump(prev, open("docs/artifacts/rel_dsl_focus_check.json", "w"), indent=1)

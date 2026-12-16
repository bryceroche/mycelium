"""W1-W (GPU, the run's settings: P=1024, C=0.001, train only): the warm-start stopping rule reaches the optimum. Fold-0 training subset
of phase seed 3 (GroupKFold(5)): a COLD fit vs a WARM fit started from the full-train optimum (a nearby solution). PASS: objectives
within 0.002 and held-out-fold prediction agreement >= 0.98. Also reports the warm fit's steps (the speed-up)."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "scripts")
import run_prism_f0f as F, run_prism_w1 as W1
from sklearn.model_selection import GroupKFold
Xtr, ytr, grp, Xte, yte = F.features(3, 1024); ncls = W1.C1
a, b = next(iter(GroupKFold(5).split(Xtr, ytr, grp)))
t = time.time(); Wf = W1.fit(Xtr, ytr, ncls); tf = time.time() - t
t = time.time(); Wc = W1.fit(Xtr[a], ytr[a], ncls); tc = time.time() - t
t = time.time(); Ww = W1.fit(Xtr[a], ytr[a], ncls, Wf[0], Wf[1]); tw = time.time() - t
agree = float((W1.probs(Wc[:2], Xtr[b]).argmax(-1) == W1.probs(Ww[:2], Xtr[b]).argmax(-1)).mean())
res = dict(obj_cold=Wc[2], obj_warm=Ww[2], steps_cold=Wc[3], steps_warm=Ww[3], sec_cold=round(tc), sec_warm=round(tw), sec_full=round(tf),
           heldout_agree=agree, PASS=bool(abs(Wc[2] - Ww[2]) <= 0.002 and agree >= 0.98))
print(json.dumps(res)); json.dump(res, open("docs/artifacts/prism_w1_warm_witness.json", "w"))

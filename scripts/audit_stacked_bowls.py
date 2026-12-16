"""Bryce's gut 12-16 (stacked bowls / musical keys as primes / white noise), zero-GPU, descriptive (exploration seed 20261215, the seed
behind the 0.483 concat read). The three lanes (window | non-word | sentence) are BOUND to frozen lane keys (prime-clock stamps:
prime_stamp_angles slot 0/1/2) and BUNDLED into ONE P-plane vector (role x filler), instead of concatenated (3P planes).
Arms: STACK_P1024 (a third of the volume), STACK_P3072 (the same volume as the concat). sklearn LR at C=0.001 (the fixed C).
Usage: python scripts/audit_stacked_bowls.py"""
import os, sys, json, warnings, time
warnings.filterwarnings("ignore"); os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
from audit_context_headroom import feats, tr, te, Ytr, Yte
from sklearn.linear_model import LogisticRegression
FW = {i: feats(i, "BASE") for i in tr + te}; FS = {i: feats(i, "SENT") for i in tr + te}
res = {}
for P in (1024, 3072):
  g = np.random.default_rng(20261215); ph = {}
  def code(k):
    if k not in ph: ph[k] = np.exp(1j * g.uniform(-np.pi, np.pi, P))
    return ph[k]
  sys.path.insert(0, "."); from mycelium.wave_v3.pure_bt import prime_stamp_angles
  KEYS = np.exp(1j * prime_stamp_angles(3, P))                # three lane keys from the prime clock (frozen)
  def lane(x, pred):
    v = np.zeros(P, complex)
    for k, n in x.items():
      if pred(k): v += n * code(k)
    r = np.sqrt((np.abs(v) ** 2).mean()); return v / r if r > 0 else v
  def enc(i, m):
    x = FW[i][m]
    z = KEYS[0] * lane(x, lambda k: k.startswith("w:")) + KEYS[1] * lane(x, lambda k: not k.startswith("w:")) + KEYS[2] * lane(FS[i][m], lambda k: k.startswith("s:"))
    return np.concatenate([z.real, z.imag]).astype(np.float32)
  t = time.time(); Xtr = np.stack([enc(i, m) for i in tr for m in range(len(FW[i]))]); Xte = np.stack([enc(i, m) for i in te for m in range(len(FW[i]))])
  ok = LogisticRegression(C=0.001, max_iter=1000).fit(Xtr, np.array(Ytr)).predict(Xte) == Yte
  res[f"STACK_P{P}"] = dict(r1=round(float(ok.mean()), 4), big=round(float(ok[Yte == 51].mean()), 3), rare=round(float(ok[Yte != 51].mean()), 3), sec=round(time.time() - t))
  print(f"STACK_P{P}", res[f"STACK_P{P}"], flush=True)
json.dump(res, open("docs/artifacts/prism_stacked_bowls.json", "w"))

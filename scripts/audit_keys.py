"""Keys census (docs/V3_PRISM_KEYS_PREREG.md): Juliet over F2X pass-1 test probabilities, with an ORACLE problem key keeping only
states whose chord matches the gold key (silent when none match)."""
import os, sys, json, collections, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_fine_pairs as AF
from audit_context_headroom import tr, te
ROWS, PAR, D = AF.ROWS, AF.PAR, AF.D
KEYS = {"K-SIZE": lambda r2: len(set(PAR[r2].tolist())), "K-SET": lambda r2: frozenset(PAR[r2].tolist()),
        "K-BAG": lambda r2: tuple(sorted(PAR[r2].tolist())), "K-FINE-SET": lambda r2: frozenset(r2.tolist())}


def run(P, key):
  ok = nb = hit = 0
  for i in te:
    if AF.JS.get(i) is None: continue
    R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(P[AF.OFF_TE[i]:AF.OFF_TE[i] + n], 1e-9))
    s = lp[np.arange(n)[None, :], R].sum(-1)
    if key is not None:
      g = KEYS[key](D["r2"][i, :n]); m = np.array([KEYS[key](R[k]) == g for k in range(len(R))])
      if m.any(): s = np.where(m, s, -np.inf); hit += 1
    ok += int(str(vals[s.argmax()]) == ROWS[i]["gold"]); nb += 1
  return ok / nb, hit / nb


if __name__ == "__main__":
  out = {}
  vocab = {k: collections.Counter(f(D["r2"][i, :len(ROWS[i]["values"])]) for i in tr) for k, f in KEYS.items()}
  for k, f in KEYS.items():
    tk = [f(D["r2"][i, :len(ROWS[i]["values"])]) for i in te if AF.JS.get(i) is not None]
    out[k] = dict(train_vocab=len(vocab[k]), test_seen=float(np.mean([vocab[k][x] > 0 for x in tk])),
                  test_seen_ge5=float(np.mean([vocab[k][x] >= 5 for x in tk])))
  for s in (5, 6):
    P = np.load(f".cache/PRISM_F2X_P1024_ps{s}_probs.npz")["te1"].astype(np.float64); base = run(P, None)[0]
    for k in KEYS:
      a, h = run(P, k); out[k][f"ps{s}"] = dict(ANS=a, d=a - base, matched=h); out[f"none_ps{s}"] = base
      print(f"[ky] ps{s} {k}: ANS {a:.4f} ({a - base:+.4f}) matched {h:.3f} | vocab {out[k]['train_vocab']} test seen {out[k]['test_seen']:.3f} (>=5: {out[k]['test_seen_ge5']:.3f})", flush=True)
  json.dump(out, open("docs/artifacts/prism_keys.json", "w"), indent=1, default=str)

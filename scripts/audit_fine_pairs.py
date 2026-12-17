"""Pairs + temperature headroom over the fine head (docs/V3_PRISM_PAIRS_HEADROOM_PREREG.md; zero-GPU, sklearn as the instrument).
Reads the F2 dump (.cache/PRISM_F2L_P1024_ps{seed}_dump_probs.npz: oof{p} train out-of-fold, te{p} test full-fit fine probabilities).
Arms per seed x pass: READER (raw), STACK0 (stacker on log p), REAL (+ partners' predicted fine distributions, left/right of the
mention), ORACLE (+ partners' gold fine colours); TEMP (Juliet's vote marginal at score/tau, tau chosen on train OOF).
Stacker: LogisticRegression C=0.1 (fixed for every arm, pinned before reading), fit on train OOF features, scored on test."""
import os, sys, json, warnings
warnings.filterwarnings("ignore"); os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_prism_w1 as W
from audit_context_headroom import tr, te
from sklearn.linear_model import LogisticRegression
ROWS, D, PAR, SUB, C2, NC = W.ROWS, W.D, W.PAR, W.SUB, W.C2, W.NC
SEEDS = [int(s) for s in os.environ.get("FP_SEEDS", "5,6").split(",")]; PASSES = (1, 3); TAUS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
JS = {i: W.juliet_states(i) for i in list(tr) + list(te) if W.PER[int(i)]["juliet"]}


def index(split):
  off, j = {}, 0
  for i in split: off[i] = j; j += len(ROWS[i]["values"])
  return off, j


OFF_TR, NTR = index(tr); OFF_TE, NTE = index(te)
Y_TR = np.array([D["r2"][i, m] for i in tr for m in range(len(ROWS[i]["values"]))])
Y_TE = np.array([D["r2"][i, m] for i in te for m in range(len(ROWS[i]["values"]))])
R1_TE = np.array([D["r1"][i, m] for i in te for m in range(len(ROWS[i]["values"]))])
pos = lambda i, m: min(ROWS[i]["mentions"][m])


def partner_block(split, off, Q):
  """(n, 2*NC): sum of partners' distributions Q[j] to the left / right of each mention (text order)."""
  B = np.zeros((len(Q), 2 * NC), np.float32)
  for i in split:
    n = len(ROWS[i]["values"]); o = off[i]
    for m in range(n):
      for j in range(n):
        if j == m: continue
        s = 0 if pos(i, j) < pos(i, m) else NC; B[o + m, s:s + NC] += Q[o + j]
  return B


def ans_read(split, off, P, tau=1.0):
  """Juliet over P: ANS (argmax state's value == gold), fine accuracy of the vote marginal at tau, mean max vote weight."""
  ans = nb = ok = nm = 0; mw = []
  for i in split:
    if JS.get(i) is None: continue
    R, vals = JS[i]; n = R.shape[1]; lp = np.log(np.maximum(P[off[i]:off[i] + n], 1e-9))
    s = lp[np.arange(n)[None, :], R].sum(-1); w = np.exp((s - s.max()) / tau); w /= w.sum(); mw.append(w.max())
    M = np.stack([np.bincount(R[:, m], weights=w, minlength=NC) for m in range(n)])
    ok += int((M.argmax(-1) == D["r2"][i, :n]).sum()); nm += n
    ans += int(str(vals[s.argmax()]) == ROWS[i]["gold"]); nb += 1
  return dict(ANS=ans / nb, marg_r2=ok / nm, maxw=float(np.mean(mw)), n=nb)


def full(lr, X):
  P = np.full((len(X), NC), 1e-9); P[:, lr.classes_] = lr.predict_proba(X); return P / P.sum(-1, keepdims=True)


if __name__ == "__main__":
  out = {}
  banked = {s: json.load(open(f".cache/PRISM_F2L_P1024_ps{s}.json"))["passes"] for s in SEEDS}
  for s in SEEDS:
    Z = np.load(f".cache/PRISM_F2L_P1024_ps{s}_dump_probs.npz")
    for p in PASSES:
      Ptr, Pte = Z[f"oof{p}"].astype(np.float64), Z[f"te{p}"].astype(np.float64); key = f"ps{s}_pass{p}"; res = {}
      raw = ans_read(te, OFF_TE, Pte); bk = banked[s][p - 1]["ANS"]
      assert abs(raw["ANS"] - bk) <= 0.002, f"dump is not the banked reader: {raw['ANS']} vs {bk}"
      res["READER"] = dict(raw, r2=float((Pte.argmax(-1) == Y_TE).mean()), r1=float(((Pte @ SUB.T).argmax(-1) == R1_TE).mean()))
      Ltr, Lte = np.log(np.maximum(Ptr, 1e-6)), np.log(np.maximum(Pte, 1e-6))
      Gtr = np.eye(NC, dtype=np.float32)[Y_TR]; Gte = np.eye(NC, dtype=np.float32)[Y_TE]
      arms = {"STACK0": (Ltr, Lte),
              "REAL": (np.hstack([Ltr, partner_block(tr, OFF_TR, Ptr)]), np.hstack([Lte, partner_block(te, OFF_TE, Pte)])),
              "ORACLE": (np.hstack([Ltr, partner_block(tr, OFF_TR, Gtr)]), np.hstack([Lte, partner_block(te, OFF_TE, Gte)]))}
      for name, (Xa, Xb) in arms.items():
        lr = LogisticRegression(C=0.1, max_iter=500).fit(Xa, Y_TR); Q = full(lr, Xb)
        res[name] = dict(ans_read(te, OFF_TE, Q), r2=float((Q.argmax(-1) == Y_TE).mean()), r1=float(((Q @ SUB.T).argmax(-1) == R1_TE).mean()))
        print(f"[fp] {key} {name} " + json.dumps({k: round(v, 4) for k, v in res[name].items()}), flush=True)
      ttr = {t: ans_read(tr, OFF_TR, Ptr, t)["marg_r2"] for t in TAUS}; tbest = max(TAUS, key=lambda t: (ttr[t], -abs(t - 1)))
      res["TEMP"] = dict(train_marg_r2={str(t): round(v, 4) for t, v in ttr.items()}, tau=tbest,
                         test_marg_r2_at_tau=ans_read(te, OFF_TE, Pte, tbest)["marg_r2"], test_marg_r2_tau1=raw["marg_r2"])
      res["COARSE_VIEW_maxw"] = None                     # the coarse W1 probabilities were not dumped; spikiness read is fine-only
      print(f"[fp] {key} TEMP " + json.dumps(res["TEMP"]), flush=True)
      out[key] = res
  for s in SEEDS:
    for p in PASSES:
      r = out[f"ps{s}_pass{p}"]; b = r["STACK0"]["ANS"]
      print(f"[fp] ps{s} pass{p}: STACK0 {b:.4f}  REAL {r['REAL']['ANS'] - b:+.4f}  ORACLE {r['ORACLE']['ANS'] - b:+.4f}  (reader {r['READER']['ANS']:.4f})")
  json.dump(out, open("docs/artifacts/prism_pairs_headroom.json", "w"), indent=1)

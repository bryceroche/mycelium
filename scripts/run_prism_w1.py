"""PRISM WEAVE W1 (docs/V3_PRISM_WEAVE_W1_PREREG.md): Bryce's 'weave, weave, weave' (12-16) + Claude's gut (the gut ruling): the
alternation as a loom. Pass 1 = the Form 0f frozen-tile reader (three lanes, one L2 linear map to round 1). Juliet decodes every
problem with label states: a state's score = sum_i log p_i(round-1 parent of its round-2 color); the VOTE over states (weights
exp(score - max)) gives each mention a round-1 marginal. The marginal is written back as a fourth lane (the notebook lane: sum_c
M(c) * frozen class code_c, RMS-normalised; soft evidence only: the bridge rule), and the reader reads again. Three passes.
CROSS-FIT (the Form 0e lesson): train-time lanes come from OUT-OF-FOLD reader posteriors (GroupKFold(5) by problem); fold fits are
warm-started only from the SAME fold's previous-pass fit (never from a fit that saw the held-out fold); full fits (test posteriors)
warm-start from the previous pass's full fit. Envs: W1_PSEED, W1_P (1024), W1_PASSES (3), W1_MAXSTEPS (20000), W1_TAG.
Amendment L (perf, 12-16): W1_FIT=lbfgs (default) fits each pass's 5 folds + full fit by L-BFGS on the GPU (one problem at a time: measured faster than one batch)
(scripts/prism_lbfgs.py; witnessed by audit_lbfgs_witness.py against sklearn's optimum); W1_FIT=adam = the original rule.
F2 (docs/V3_PRISM_FINE_F2_PREREG.md): W1_HEAD=fine reads ROUND-2 colours (283 classes); Juliet scores states by the fine colours
themselves; the notebook lane carries fine marginals; C chosen once by train-only GroupKFold CV of fine accuracy over GRID."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tinygrad import Tensor, TinyJit
from tinygrad.nn.optim import Adam
import run_prism_f0f as F

PSEED = int(os.environ.get("W1_PSEED", "5")); P = int(os.environ.get("W1_P", "1024")); PASSES = int(os.environ.get("W1_PASSES", "3"))
MAXSTEPS = int(os.environ.get("W1_MAXSTEPS", "20000")); C = 0.001; TOL = 1e-6
FIT = os.environ.get("W1_FIT", "lbfgs"); HEAD = os.environ.get("W1_HEAD", "coarse"); GRID = (0.0003, 0.001, 0.003)
DUMP = os.environ.get("W1_DUMP", "0") == "1"                     # save per-pass OOF / test probabilities (headroom reads)
TAG = os.environ.get("W1_TAG", f"PRISM_{'F2' if HEAD == 'fine' else 'W1'}{'L' if FIT == 'lbfgs' else ''}_P{P}_ps{PSEED}")
D = np.load(".cache/prism_f1_data.npz"); SUB = D["SUB"]; C2 = int(D["C2"]); C1 = int(D["C1"])
PER = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
CMAP = {int(c, 16): k for k, c in enumerate(D["r2_colors"])}; PAR = np.where(SUB.sum(0) > 0, SUB.argmax(0), 0)
NC = C2 + 1 if HEAD == "fine" else C1                                                              # the head's class space
ROWS = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]


def fit(X, y, ncls, W0=None, b0=None):
  """F.fit's converged rule (Amendment A), with an optional warm start."""
  n, d = X.shape
  W = Tensor(W0 if W0 is not None else np.zeros((d, ncls), np.float32)).contiguous().realize()
  b = Tensor(b0 if b0 is not None else np.zeros(ncls, np.float32)).contiguous().realize()
  W.requires_grad = b.requires_grad = True; lr = Tensor([0.05]).contiguous().realize(); opt = Adam([W, b], lr=0.05); opt.lr = lr
  Xt, Yt = Tensor(X), Tensor(np.eye(ncls, dtype=np.float32)[y]); lam = 1.0 / (2 * C * n)
  @TinyJit
  def step():
    with Tensor.train():
      opt.zero_grad(); lg = Xt @ W + b
      lo = (lg.logsumexp(-1) - (lg * Yt).sum(-1)).mean() + lam * (W * W).sum(); lo.backward(); opt.step(); return lo.realize()
  prev, k = None, 0
  for k in range(1, MAXSTEPS + 1):
    lo = step()
    if k % 200 == 0:
      cur = float(lo.numpy())
      if prev is not None:
        if cur > prev: lr.assign(lr * 0.5).realize()
        elif (prev - cur) / max(abs(prev), 1e-12) < TOL: break
      prev = cur
  return W.detach().numpy(), b.detach().numpy(), float(lo.numpy()), k


def probs(Wb, X):
  lg = X @ Wb[0] + Wb[1]; lg = lg - lg.max(-1, keepdims=True); p = np.exp(lg); return p / p.sum(-1, keepdims=True)


def juliet_states(i):
  z = np.load(f".cache/prism_f1_juliet/{int(i)}.npz")
  if len(z["sig_r2"]) == 0: return None
  CL = np.vectorize(lambda c: CMAP.get(int(c), C2))(z["sig_r2"]).astype(np.int64)            # (S, n) fine colour per state
  R = CL if HEAD == "fine" else PAR[CL]                                                         # the head's labels per state
  return R, z["values"][z["sig_value"]]


def weave_lane(i, p, JS):
  """-> (marginal M (n, C1) or None, joint argmax state's round-1 (n,) or None, the argmax state's value or None)."""
  if JS.get(i) is None: return None, None, None
  R, vals = JS[i]; n = R.shape[1]; lp = np.log(np.maximum(p, 1e-9))
  s = lp[np.arange(n)[None, :], R].sum(-1); w = np.exp(s - s.max()); w /= w.sum()
  M = np.stack([np.bincount(R[:, m], weights=w, minlength=NC) for m in range(n)])
  return M, R[s.argmax()], vals[s.argmax()]


def lane_vecs(M, codes):
  z = M @ codes; r = np.sqrt((np.abs(z) ** 2).mean(-1, keepdims=True)); z = z / np.maximum(r, 1e-9)
  return np.concatenate([z.real, z.imag], -1).astype(np.float32)


if __name__ == "__main__":
  from sklearn.model_selection import GroupKFold
  from audit_context_headroom import tr, te
  t0 = time.time(); Xtr, ytr, grp, Xte, yte = F.features(PSEED, P); ncls = NC; C_ = C
  idx_tr = [(i, m) for i in tr for m in range(len(ROWS[i]["values"]))]; idx_te = [(i, m) for i in te for m in range(len(ROWS[i]["values"]))]
  assert len(idx_tr) == len(Xtr) and len(idx_te) == len(Xte)
  JS = {i: juliet_states(i) for i in list(tr) + list(te) if PER[int(i)]["juliet"]}
  codes = np.exp(1j * np.random.default_rng(PSEED + 1000).uniform(-np.pi, np.pi, (NC, P)))       # frozen class codes (head space)
  if HEAD == "fine":
    yh_tr = np.array([D["r2"][i, m] for i, m in idx_tr]); yh_te = np.array([D["r2"][i, m] for i, m in idx_te])
    mk = yh_te < C2                                          # 28 test mentions (1.3%) carry a colour unseen in train (= C2)
    assert (PAR[yh_tr] == ytr).all() and (PAR[yh_te[mk]] == yte[mk]).all()
  else: yh_tr, yh_te = ytr, yte
  to_r1 = (lambda Pm: Pm @ SUB.T) if HEAD == "fine" else (lambda Pm: Pm)                       # fine probs summed per parent
  folds = list(GroupKFold(5).split(Xtr, ytr, grp))
  for a, b_ in folds: assert not set(grp[a]) & set(grp[b_])                                       # no problem straddles a fold
  Ltr = np.zeros((len(Xtr), 2 * P), np.float32); Lte = np.zeros((len(Xte), 2 * P), np.float32)
  prevW = {f: None for f in range(5)}; prevFull = None; hist = []; cv = {}; DP = {}
  if os.environ.get("W1_C"): C_ = float(os.environ["W1_C"]); print(f"[w1] {TAG} C pinned {C_}", flush=True)   # V3_PRISM_BIND
  elif HEAD == "fine" and FIT == "lbfgs":                   # C once, train-only CV on the pass-1 design (fine accuracy)
    from prism_lbfgs import fit_batch
    X1 = np.concatenate([Xtr, Ltr], 1)
    for Cg in GRID:
      Ws, bs, *_ = fit_batch(X1, yh_tr, [a for a, _ in folds], Cg, ncls)
      cv[Cg] = float(np.mean([((X1[b_] @ Ws[f] + bs[f]).argmax(-1) == yh_tr[b_]).mean() for f, (a, b_) in enumerate(folds)]))
      print(f"[w1] {TAG} CV C {Cg} fine acc {cv[Cg]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    C_ = max(GRID, key=lambda c: (cv[c], -c))
  print(f"[w1] {TAG} | features {Xtr.shape} juliet problems {sum(v is not None for v in JS.values())} | {Tensor.zeros(1).device} ({time.time() - t0:.0f}s)", flush=True)
  for ps in range(1, PASSES + 1):
    XT, XE = np.concatenate([Xtr, Ltr], 1), np.concatenate([Xte, Lte], 1)
    OOF = np.zeros((len(Xtr), ncls)); steps = []
    if FIT == "lbfgs":
      from prism_lbfgs import fit_batch
      rws = [a for a, _ in folds] + [np.arange(len(XT))]
      W0 = None if prevFull is None else [prevW[f][0] for f in range(5)] + [prevFull[0]]
      b0 = None if prevFull is None else [prevW[f][1] for f in range(5)] + [prevFull[1]]
      Ws, bs, fo, its, ev, fsec = fit_batch(XT, yh_tr, rws, C_, ncls, W0=W0, b0=b0)
      for f, (a, b_) in enumerate(folds): prevW[f] = (Ws[f], bs[f]); OOF[b_] = probs((Ws[f], bs[f]), XT[b_])
      prevFull = (Ws[5], bs[5]); PE = probs(prevFull, XE); lo = float(fo[5]); steps = its.tolist()
    else:
      for f, (a, b_) in enumerate(folds):
        W0, b0 = prevW[f] if prevW[f] is not None else (None, None)
        W, bb, lo, k = fit(XT[a], yh_tr[a], ncls, W0, b0); prevW[f] = (W, bb); OOF[b_] = probs((W, bb), XT[b_]); steps.append(k)
      W0, b0 = prevFull if prevFull is not None else (None, None)
      W, bb, lo, k = fit(XT, yh_tr, ncls, W0, b0); prevFull = (W, bb); PE = probs((W, bb), XE); steps.append(k)
    # metrics on test (this pass)
    off_te = {}; j = 0
    for i in te: off_te[i] = j; j += len(ROWS[i]["values"])
    pm = jt = nm = ans = npb = 0
    for i in te:
      n = len(ROWS[i]["values"]); M, Rb, v = weave_lane(i, PE[off_te[i]:off_te[i] + n], JS)
      if M is None: continue
      y1 = D["r1"][i, :n]; pm += int((to_r1(PE[off_te[i]:off_te[i] + n]).argmax(-1) == y1).sum())
      jt += int(((PAR[Rb] if HEAD == "fine" else Rb) == y1).sum()); nm += n
      ans += int(str(v) == ROWS[i]["gold"]); npb += 1
    rec = dict(ps=ps, r1_all=float((to_r1(PE).argmax(-1) == yte).mean()), r1_jul=pm / nm, joint_jul=jt / nm, ANS=ans / npb, n_ans=npb,
               oof_r1=float((to_r1(OOF).argmax(-1) == ytr).mean()), train_obj=lo, steps=steps, sec=round(time.time() - t0))
    if HEAD == "fine": rec.update(r2_all=float((PE.argmax(-1) == yh_te).mean()), oof_r2=float((OOF.argmax(-1) == yh_tr).mean()))
    if DUMP: DP[f"oof{ps}"] = OOF.astype(np.float32); DP[f"te{ps}"] = PE.astype(np.float32)
    hist.append(rec); print(f"[w1] {TAG} pass {ps} " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    if ps == PASSES: break
    # write back: train lanes from OUT-OF-FOLD posteriors, test lanes from the full fit
    off_tr = {}; j = 0
    for i in tr: off_tr[i] = j; j += len(ROWS[i]["values"])
    for i in tr:
      n = len(ROWS[i]["values"]); M, _, _ = weave_lane(i, OOF[off_tr[i]:off_tr[i] + n], JS)
      Ltr[off_tr[i]:off_tr[i] + n] = lane_vecs(M, codes) if M is not None else 0.0
    for i in te:
      n = len(ROWS[i]["values"]); M, _, _ = weave_lane(i, PE[off_te[i]:off_te[i] + n], JS)
      Lte[off_te[i]:off_te[i] + n] = lane_vecs(M, codes) if M is not None else 0.0
  if DUMP: np.savez(f".cache/{TAG}_probs.npz", **DP)
  json.dump(dict(tag=TAG, pseed=PSEED, P=P, C=C_, head=HEAD, cv=cv, passes=hist), open(f".cache/{TAG}.json", "w"))
  print(f"[w1] {TAG} FINAL ANS " + " / ".join(f"{h['ANS']:.4f}" for h in hist) + " | r1_all " + " / ".join(f"{h['r1_all']:.4f}" for h in hist), flush=True)

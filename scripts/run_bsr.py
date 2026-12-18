"""Binding Step Reader (docs/V3_TWO_TREES_BSR_PREREG.md + Amendment A): GPU side. Pure-BT forward in tinygrad: learned phasors
bind the pair's terms (contents, bridge, question, conjugate-bind match scalars on frozen roles, relative prime address); 3 weight-
tied breaths with the state replaced (z <- unit(z0 * M z)); M and M_out = 16 complex Householder reflections + diagonal phase; scores
only against FROZEN op codes, plus tau_T x the transformation tree's lookup evidence. Local teacher-forced loss over (pair x op).
Usage: run_bsr.py --prep | --witness | --train (BSR_ARM=bsr|bsr0, BSR_SEED) | --tree (decode with the tree alone)."""
import os, sys, json, time, math, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import bsr_data as BD
from bsr_data import P, NP_, NMU, SMAX, NG, PAIRS, GPAIRS, OPS
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.nn.optim import Adam
from mycelium.wave_v3.pure_bt import _CRefl, _cmul, _unit

ARM = os.environ.get("BSR_ARM", "bsr"); SEED = int(os.environ.get("BSR_SEED", "1")); B = 32; STEPS = int(os.environ.get("BSR_STEPS", "3000"))
PREP = f".cache/bsr_prep_skd_P{P}.pkl"; TAG = f"bsr_{ARM}_s{SEED}"


# ------------------------------------------------------------------ prep (CPU): problems, gold trajectories, trees, arrays
def prep():
  from sklearn.model_selection import GroupKFold
  t0 = time.time(); cache = {}; skipped = []
  for i in BD.tr + BD.te:
    prob = BD.Problem(i); steps = BD.gold_steps(prob)
    L = BD.trajectory(prob, steps) if steps is not None else None
    if L is None: skipped.append(i); continue
    cache[i] = (prob, steps, L, BD.states(prob, steps))
  trc = [i for i in BD.tr if i in cache]
  print(f"[bsr] prep: {len(cache)} problems ({len(skipped)} skipped: layout), {time.time() - t0:.0f}s", flush=True)
  folds = {}
  for f, (_, b) in enumerate(GroupKFold(5).split(trc, groups=trc)):
    for j in b: folds[trc[j]] = f
  full = BD.build_tree(trc, cache); parts = {f: BD.build_tree([i for i in trc if folds[i] == f], cache) for f in range(5)}
  prior = full[1] / full[1].sum(); trees = {f: BD.TreeSK(BD.tree_minus(full, parts[f])[0], prior) for f in range(5)}
  trees["all"] = BD.TreeSK(full[0], prior)
  print(f"[bsr] tree: {len(full[0])} keys, label counts {full[1].tolist()} ({time.time() - t0:.0f}s)", flush=True)
  arrays = {i: BD.problem_arrays(cache[i][0], cache[i][2], trees[folds.get(i, "all")]) for i in cache}
  print(f"[bsr] arrays done ({time.time() - t0:.0f}s)", flush=True)
  rng = np.random.default_rng(0); dev = set(rng.choice(trc, size=len(trc) // 10, replace=False).tolist())
  pickle.dump(dict(cache=cache, arrays=arrays, folds=folds, dev=dev, trees=trees, skipped=skipped), open(PREP, "wb"), protocol=4)


# ------------------------------------------------------------------ the model (pure BT; tinygrad)
def _const(x): return Tensor(np.ascontiguousarray(x, dtype=np.float32)).realize()
SA = np.zeros((NP_, SMAX), np.float32); SB = np.zeros((NP_, SMAX), np.float32); SBR = np.zeros((NP_, len(GPAIRS)), np.float32)
for _p, (_a, _b) in enumerate(PAIRS):
  SA[_p, _a] = 1; SB[_p, _b] = 1
  if _a < NG and _b < NG and _a != _b: SBR[_p, BD.GPI[(min(_a, _b), max(_a, _b))]] = 1


class BSR:
  def __init__(self, seed):
    Tensor.manual_seed(seed)
    self.th = Tensor.uniform(7, P, low=-math.pi, high=math.pi, dtype=dtypes.float32)
    self.m, self.mo = _CRefl(P, 16), _CRefl(P, 16)
    self.log_tau = Tensor([math.log(10.0), 0.0], dtype=dtypes.float32)
    self.SA, self.SB, self.SBR = _const(SA), _const(SB), _const(SBR)
    self.RMr, self.RMi = _const(BD.RHO_M.real), _const(BD.RHO_M.imag); self.OPr, self.OPi = _const(BD.OPC.real), _const(BD.OPC.imag)
    self.OM = _const(BD.OMEGA); self.ORr, self.ORi = _const(BD.ORDER.real), _const(BD.ORDER.imag)
  def params(self): return [self.th, self.m.vr, self.m.vi, self.m.alpha, self.mo.vr, self.mo.vi, self.mo.alpha, self.log_tau]
  def scores(self, Cr, Ci, Ar, Ai, BRr, BRi, Qr, Qi, MU, ET, TP):
    n = Cr.shape[0]
    sel = lambda S, X: S.unsqueeze(0).expand(n, *S.shape) @ X
    car, cai, cbr, cbi = sel(self.SA, Cr), sel(self.SA, Ci), sel(self.SB, Cr), sel(self.SB, Ci)
    brr, bri = sel(self.SBR, BRr), sel(self.SBR, BRi)
    qr, qi = Qr.unsqueeze(1).expand(n, NP_, P), Qi.unsqueeze(1).expand(n, NP_, P)
    mtr, mti = MU @ self.RMr, MU @ self.RMi                                    # match scalars riding frozen role codes
    dar, dai, dbr, dbi = sel(self.SA, Ar), sel(self.SA, Ai), sel(self.SB, Ar), sel(self.SB, Ai)
    adr, adi = dar * dbr + dai * dbi, dai * dbr - dar * dbi                     # relative prime address: a * conj(b)
    d = (self.SA.unsqueeze(0).expand(n, *self.SA.shape) @ TP.unsqueeze(-1) - self.SB.unsqueeze(0).expand(n, *self.SB.shape) @ TP.unsqueeze(-1))
    ang = (1 + d.abs()).log2() * (1 / math.log2(10)) * self.OM                  # Amendment D: log-10 distance clock
    fw = (d > 0).cast(dtypes.float32)
    orr_, ori_ = fw * self.ORr[1] + (1 - fw) * self.ORr[0], fw * self.ORi[1] + (1 - fw) * self.ORi[0]
    ldr, ldi = _cmul(orr_, ori_, ang.cos(), ang.sin())
    c, s = self.th.cos(), self.th.sin(); zr, zi = 0, 0
    for t, (xr, xi) in enumerate(((car, cai), (cbr, cbi), (brr, bri), (qr, qi), (mtr, mti), (adr, adi), (ldr, ldi))):
      br_, bi_ = _cmul(c[t], s[t], xr, xi); zr, zi = zr + br_, zi + bi_
    z0r, z0i = _unit(zr, zi); zr, zi = _unit(*self.m(z0r, z0i))
    for _ in range(2): zr, zi = _unit(*_cmul(z0r, z0i, *self.m(zr, zi)))       # breaths: state REPLACED, weight-tied
    orr, ori = self.mo(zr, zi)
    tau = self.log_tau.exp()
    s_bt = (orr @ self.OPr.T + ori @ self.OPi.T) * (tau[0] / P)               # cleanup against FROZEN op codes
    return s_bt + tau[1] * ET


def loss_of(S, AM, Y):
  allm = AM.unsqueeze(-1).expand(*S.shape)
  return ((S.masked_fill(allm.logical_not(), -1e4)).flatten(1).logsumexp(-1) - S.masked_fill(Y.logical_not(), -1e4).flatten(1).logsumexp(-1)).mean()


def batch_arrays(arrs, zero_mu):
  st = lambda k: np.stack([a[k] for a in arrs])
  C, A, BR, Q = st("C"), st("A"), st("BR"), st("Q")
  MU = st("MU") * (0.0 if zero_mu else 1.0)
  return [C.real, C.imag, A.real, A.imag, BR.real, BR.imag, Q.real, Q.imag, MU, st("ET"), st("TP")]


def to_t(xs): return [Tensor(np.ascontiguousarray(x, dtype=np.float32)).realize() for x in xs]


def load():
  return pickle.load(open(PREP, "rb"))


def state_list(D, probs):
  return [(i, k, am, Y) for i in probs for k, am, Y in D["cache"][i][3]]


def make_eval(model, n):
  @TinyJit
  def f(*xs): return model.scores(*xs).realize()
  return f


def eval_tf(model, D, probs, zero_mu, evalf, bs=B):
  """Teacher-forced metrics: valid-step top-1, op accuracy at gold pairs, first-pair top-1 on >= 3 givens, mean loss."""
  SL = state_list(D, probs); top1, opacc, first, loss = [], [], [], []
  for s0 in range(0, len(SL), bs):
    ch = SL[s0:s0 + bs]; pad = ch + [ch[-1]] * (bs - len(ch))
    S = evalf(*to_t(batch_arrays([D["arrays"][i] for i, *_ in pad], zero_mu))).numpy()[:len(ch)]
    for (i, k, am, Y), s in zip(ch, S):
      s = np.where(am[:, None], s, -1e9); fl = s.reshape(-1); lse = np.logaddexp.reduce(fl[fl > -1e8])
      loss.append(lse - np.logaddexp.reduce(fl[Y.reshape(-1)])); q = int(fl.argmax()); top1.append(Y.reshape(-1)[q])
      for p in np.where(Y.any(1))[0]: opacc.append(Y[p, int(s[p].argmax())])
      if k == 0 and D["cache"][i][0].ng >= 3: first.append(Y[int(s.max(1).argmax())].any())
  return dict(top1=float(np.mean(top1)), op_at_gold_pair=float(np.mean(opacc)), first_pair_ge3=float(np.mean(first)), loss=float(np.mean(loss)), n_states=len(SL))


def prism_correct():
  os.environ["W1_HEAD"] = "fine"; os.environ.setdefault("DEV", "PCI+AMD")
  import audit_fine_pairs as AF
  out = {}
  for s, path in ((5, ".cache/PRISM_F2XC_P1024_ps5_probs.npz"), (6, ".cache/PRISM_F2X_P1024_ps6_probs.npz")):
    Pm = np.load(path)["te1"].astype(np.float64); d = {}
    for i in BD.te:
      if AF.JS.get(i) is None: continue
      R, vals = AF.JS[i]; n = R.shape[1]; lp = np.log(np.maximum(Pm[AF.OFF_TE[i]:AF.OFF_TE[i] + n], 1e-9))
      d[i] = int(str(vals[lp[np.arange(n)[None, :], R].sum(-1).argmax()]) == BD.ROWS[i]["gold"])
    out[s] = d
  return out


def decode_all(D, score_fn, probs):
  res = {}
  for i in probs:
    if i not in D["cache"]:                                       # does not fit the layout (> 5 givens / > 9 steps): counted wrong
      res[i] = dict(correct=0, consistent=False, finished=False, ng=len(BD.ROWS[i]["values"])); continue
    prob = D["cache"][i][0]; tree = D["trees"]["all"]
    ans, cons, fin = BD.decode(prob, tree, score_fn)
    res[i] = dict(correct=int(ans is not None and ans == prob.gold), consistent=cons, finished=fin, ng=prob.ng)
  return res


def summarize(res, prism):
  out = {"all": float(np.mean([r["correct"] for r in res.values()])), "n_all": len(res)}
  j = [i for i in res if i in prism[5]]; out["juliet585"] = float(np.mean([res[i]["correct"] for i in j])); out["n_juliet"] = len(j)
  g5 = [i for i in res if res[i]["ng"] >= 5]; out["ng5"] = float(np.mean([res[i]["correct"] for i in g5])) if g5 else None; out["n_ng5"] = len(g5)
  out["finished"] = float(np.mean([r["finished"] for r in res.values()]))
  rng = np.random.default_rng(0)
  for s in (5, 6):
    d = np.array([res[i]["correct"] - prism[s][i] for i in j], float); idx = rng.integers(0, len(d), (2000, len(d)))
    out[f"prism_s{s}"] = float(np.mean([prism[s][i] for i in j])); out[f"d_vs_prism_s{s}"] = [float(d.mean()), float(d[idx].mean(1).std())]
  return out


def beam_scorer(model, zero_mu):
  f = make_eval(model, 8)
  def score_fn(arrs, ams):
    n = len(arrs); pad = arrs + [arrs[-1]] * (8 - n)
    return f(*to_t(batch_arrays(pad, zero_mu))).numpy()[:n]
  return score_fn


# ------------------------------------------------------------------ train
def train(D, model, probs, steps, zero_mu, log=True, dev=None):
  SL = state_list(D, probs); rng = np.random.default_rng(SEED)
  opt = Adam(model.params(), lr=1e-3)
  @TinyJit
  def step(*xs):
    with Tensor.train():
      opt.zero_grad(); *ins, AM, Y = xs; lo = loss_of(model.scores(*ins), AM, Y); lo.backward(); opt.step(); return lo.realize()
  evalf = make_eval(model, B); best = (1e9, None); hist = []; t0 = time.time()
  for it in range(1, steps + 1):
    ch = [SL[j] for j in rng.integers(0, len(SL), B)]
    xs = batch_arrays([D["arrays"][i] for i, *_ in ch], zero_mu) + [np.stack([am for _, _, am, _ in ch]), np.stack([Y for *_, Y in ch])]
    ts = to_t(xs[:-2]) + [Tensor(xs[-2]).realize(), Tensor(xs[-1]).realize()]
    lo = float(step(*ts).numpy())
    if dev is not None and it % 250 == 0:
      m = eval_tf(model, D, dev, zero_mu, evalf); hist.append(dict(step=it, train_loss=lo, **m))
      if m["loss"] < best[0]: best = (m["loss"], [p.numpy().copy() for p in model.params()])
      if log: print(f"[bsr] {TAG} step {it} train {lo:.4f} dev loss {m['loss']:.4f} top1 {m['top1']:.4f} op {m['op_at_gold_pair']:.4f} ({time.time() - t0:.0f}s)", flush=True)
  if best[1] is not None:
    for p, v in zip(model.params(), best[1]): p.assign(Tensor(v)).realize()
  return hist, evalf


# ------------------------------------------------------------------ witnesses
def witness():
  D = load(); out = {}
  te_ = [i for i in BD.te if i in D["cache"]]; ok = 0; n = 0
  for i in BD.te:
    n += 1
    if i not in D["cache"]: continue
    prob, steps, L, _ = D["cache"][i]; ans, cons, fin = BD.decode(prob, D["trees"]["all"], None, steps_force=steps)
    ok += int(fin and ans == prob.gold)
  out["W1_harness"] = ok / n; print(f"[bsr] W1 harness (forced gold steps -> stop rule + gold answer): {ok}/{n} = {ok / n:.4f} (bar 0.95)", flush=True)
  rng = np.random.default_rng(1); same = max(abs(float((BD.code(w) * BD.code(w).conj()).real.mean()) - 1) for w in ("per", "each", "apples"))
  diff = np.array([float((BD.code(str(a)) * BD.code(str(b)).conj()).real.mean()) for a, b in rng.integers(0, 10 ** 9, (100000, 2))])
  out["W2"] = dict(same_dev=same, diff_frac_le_025=float((np.abs(diff) <= 0.25).mean())); print(f"[bsr] W2 conjugate match: same-word |mu-1| {same:.2e}; |mu| <= 0.25 for {out['W2']['diff_frac_le_025']:.5f} of 100k (bar 0.999)", flush=True)
  near = abs(float((BD.logd_code(1) * BD.logd_code(2).conj()).real.mean())); far = abs(float((BD.logd_code(1) * BD.logd_code(40).conj()).real.mean()))
  out["W6_logd"] = dict(near_1_2=near, far_1_40=far); print(f"[bsr] W6 log-10 distance: cos(1,2) {near:.3f} > cos(1,40) {far:.3f}; order flips sign code", flush=True)
  m = BSR(1); zr, zi = Tensor.randn(4, P), Tensor.randn(4, P); orr, ori = m.m(zr, zi)
  dn = float(((orr * orr + ori * ori).sum(-1).sqrt() - (zr * zr + zi * zi).sum(-1).sqrt()).abs().max().numpy())
  out["W3_unitary"] = dn; print(f"[bsr] W3 unitary: max norm change {dn:.2e} (bar 1e-4 relative to ~32)", flush=True)
  trs = [i for i in BD.tr if i in D["cache"]][:64]; ch = state_list(D, trs)[:B]
  xs = to_t(batch_arrays([D["arrays"][i] for i, *_ in ch], False)); f = make_eval(m, B)
  a1 = f(*xs).numpy(); a2 = m.scores(*xs).numpy(); out["W4_parity"] = float(np.abs(a1 - a2).max())
  print(f"[bsr] W4 forward parity (JIT eval vs plain forward): {out['W4_parity']:.2e} (bar 1e-4)", flush=True)
  m5 = BSR(1); _, ev = train(D, m5, trs, 1500, False, log=False)
  r = eval_tf(m5, D, trs, False, ev); out["W5_overfit64"] = r; print(f"[bsr] W5 overfit 64 problems: teacher-forced top-1 {r['top1']:.4f} (bar 0.80)", flush=True)
  json.dump(out, open("docs/artifacts/bsr_witness.json", "w"), indent=1)


if __name__ == "__main__":
  if "--prep" in sys.argv: prep()
  elif "--witness" in sys.argv: witness()
  elif "--tree" in sys.argv:
    D = load(); prism = prism_correct()
    res = decode_all(D, lambda arrs, ams: np.stack([a["ET"] for a in arrs]), BD.te)
    out = summarize(res, prism); print("[bsr] TREE " + json.dumps(out), flush=True)
    json.dump(dict(summary=out, per={int(k): v for k, v in res.items()}), open("docs/artifacts/bsr_tree.json", "w"), indent=1)
  elif "--train" in sys.argv:
    D = load(); zero_mu = ARM == "bsr0"; trs = [i for i in BD.tr if i in D["cache"] and i not in D["dev"]]
    dev = [i for i in BD.tr if i in D["dev"] and i in D["cache"]]
    model = BSR(SEED); t0 = time.time()
    hist, evalf = train(D, model, trs, STEPS, zero_mu, dev=dev)
    np.savez(f".cache/{TAG}.npz", *[p.numpy() for p in model.params()])
    tf = eval_tf(model, D, [i for i in BD.te if i in D["cache"]], zero_mu, evalf)
    print(f"[bsr] {TAG} teacher-forced test {json.dumps(tf)}", flush=True)
    prism = prism_correct(); res = decode_all(D, beam_scorer(model, zero_mu), BD.te); out = summarize(res, prism)
    print(f"[bsr] {TAG} END-TO-END {json.dumps(out)} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(summary=out, teacher_forced=tf, hist=hist, per={int(k): v for k, v in res.items()}), open(f"docs/artifacts/{TAG}.json", "w"), indent=1)

"""Binding Step Reader, data side (docs/V3_TWO_TREES_BSR_PREREG.md + Amendment A). CPU / numpy only.
Frozen codes (words by hash, prime stamps, log-10 digit x decade register, base-10 altitude gear, roles, op codes); slots (givens and
notebook results as wave packets); per-pair terms (bridge, relative address, conjugate-bind match scalars); the transformation-tree
lookup (map -> shuffle -> reduce counts over role x word keys, cross-fit by fold); teacher-forced states; the beam decoder with the
exact executor (the alternation: neural proposes, symbolic disposes)."""
import os, sys, hashlib, collections, math
from fractions import Fraction
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from mycelium.wave_v3.pure_bt import prime_stamp_angles
from audit_motifs import ROWS, tr, te

P = int(os.environ.get("BSR_P", "512")); SEED = 20261218
NG, NR = 5, 9; SMAX = NG + NR; OFFS = (-2, -1, 1, 2, 3); WIN = 4; OPS = ("add", "sub", "mul", "div"); LABELS = ("none",) + OPS
PAIRS = [(a, b) for a in range(SMAX) for b in range(SMAX)]; NP_ = len(PAIRS)
GPAIRS = [(i, j) for i in range(NG) for j in range(i + 1, NG)]; GPI = {p: k for k, p in enumerate(GPAIRS)}
NMU = len(OFFS) * len(OFFS) + 2 * len(OFFS)
_rng = np.random.default_rng(SEED)
def _ph(n): return np.exp(1j * _rng.uniform(-np.pi, np.pi, (n, P))).astype(np.complex64)
STAMP = np.exp(1j * prime_stamp_angles(260, P)).astype(np.complex64)           # the prime clock (address / when)
DIGIT, DECADE = _ph(10), _ph(12)                                                 # the log-10 clock: 12-digit register 10^-4..10^7
RHO_W, RHO_V, RHO_0, RHO_1 = _ph(4)
OPC = _ph(4); RHO_M = _ph(NMU)
ALT = np.exp(1j * 2 * np.pi * (1 + np.arange(P) % 9)[None, :] * np.arange(12)[:, None] / 10).astype(np.complex64)   # altitude gear
_codes = {}
isnum = lambda w: any(ch.isdigit() for ch in w)
norm = lambda w: "#" if isnum(w) else w
def unit(z): return (z / np.maximum(np.abs(z), 1e-6)).astype(np.complex64)
def rmsn(z): r = np.sqrt((np.abs(z) ** 2).mean()); return (z / r).astype(np.complex64) if r > 1e-9 else z.astype(np.complex64)


def code(w):
  """A word's FROZEN phasor, seeded by its hash: every word (train or test) has one; no learned embedding."""
  if w not in _codes:
    g = np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16) ^ SEED)
    _codes[w] = np.exp(1j * g.uniform(-np.pi, np.pi, P)).astype(np.complex64)
  return _codes[w]


def magnitude(v):
  x = abs(float(v)); z = np.zeros(P, np.complex64)
  for k in range(-4, 8): z += DIGIT[int(math.floor(x / 10 ** k + 1e-9)) % 10] * DECADE[k + 4]
  return unit(z)


class Slot:
  __slots__ = ("val", "c", "sets", "pos", "depth", "given", "tpos")
  def __init__(self, val, c, sets, pos, depth, given, tpos=0):
    self.val, self.c, self.sets, self.pos, self.depth, self.given = val, c, sets, pos, depth, given
    self.tpos = tpos                                           # Amendment D: text frontier (a result: the later operand's)


def topo(rel):
  done, out, todo = set(), [], list(range(len(rel))); prod = {x["result"] for x in rel}
  while todo:
    for k in list(todo):
      if all(a not in prod or a in done for a in rel[k]["args"]): out.append(k); done.add(rel[k]["result"]); todo.remove(k)
  return [rel[k] for k in out]


class Problem:
  def __init__(self, i):
    r = ROWS[i]; T = r["toks"]; f = r["fnf"]; self.i = i
    self.gv = [x["var"] for x in f if x["ftype"] == "given"]; self.ng = len(self.gv)
    gval = {x["var"]: Fraction(str(x["value"])) for x in f if x["ftype"] == "given"}
    self.rel = topo([x for x in f if x["ftype"] == "rel"]); self.query = r["query"]
    self.gold = Fraction(str(r["gold"]).replace(",", ""))
    M = r["mentions"]; self.givens = []
    for k, v in enumerate(self.gv):
      W = np.zeros(P, np.complex64); sets = {o: set() for o in OFFS}
      for m in M[k]:
        for o in range(-WIN, WIN + 1):
          if o and 0 <= m + o < len(T):
            W += STAMP[o + WIN] * code(norm(T[m + o]))
            if o in sets and not isnum(T[m + o]): sets[o].add(T[m + o])
      c = unit(RHO_W * rmsn(W) + RHO_V * magnitude(gval[v])) * ALT[0]
      self.givens.append(Slot(gval[v], c, sets, M[k][0] if M[k] else 0, 0, True, M[k][0] if M[k] else 0))
    self.bridge = np.zeros((len(GPAIRS), P), np.complex64); self.bwords = {}
    for (a, b), k in GPI.items():
      if b >= self.ng: continue
      u, v = min(((u, v) for u in M[a] for v in M[b]), key=lambda uv: abs(uv[0] - uv[1])) if M[a] and M[b] else (0, 0)
      lo, hi = sorted((u, v)); ws = T[lo + 1:hi][:8]
      self.bridge[k] = rmsn(sum((STAMP[j + 1] * code(norm(w)) for j, w in enumerate(ws)), np.zeros(P, np.complex64)))
      self.bwords[(a, b)] = {w for w in ws if not isnum(w)}
    Q = T[r["q_tok"]:][:12]
    self.q = rmsn(sum((STAMP[j] * code(norm(w)) for j, w in enumerate(Q)), np.zeros(P, np.complex64)))
    self.qwords = {w for w in Q if not isnum(w)}


def result_slot(a, b, op, k):
  """A notebook slot: message passing (op code * roles * operand contents), altitude = depth on the log-10 gear."""
  depth = 1 + max(a.depth, b.depth)
  c = unit(OPC[OPS.index(op)] * (RHO_0 * a.c + RHO_1 * b.c)) * ALT[min(depth, 11)]
  sets = {o: a.sets[o] | b.sets[o] for o in OFFS}
  x, y = a.val, b.val
  val = x + y if op == "add" else x - y if op == "sub" else x * y if op == "mul" else (x / y if y != 0 else None)
  return Slot(val, c, sets, 200 + k, depth, False, max(a.tpos, b.tpos))


def slot_index(prob, k): return k if k < prob.ng else None


def layout(prob, results):
  """-> list of SMAX slots (None where empty): givens at 0..ng-1, notebook results at NG + k."""
  L = [None] * SMAX
  for k, s in enumerate(prob.givens): L[k] = s
  for k, s in enumerate(results): L[NG + k] = s
  return L


def mu_table(prob, L):
  """(NP_, NMU) conjugate-bind match scalars: mu[o, o'] = max Re mean(code(x) conj code(y)) over the words slot a carries at offset
  o and slot b at o' (1 when the same word, noise otherwise), plus each slot's match against the question's words."""
  vocab = sorted(set(prob.qwords).union(*[s.sets[o] for s in L if s is not None for o in OFFS]))
  out = np.zeros((NP_, NMU), np.float32)
  if not vocab: return out
  ix = {w: k for k, w in enumerate(vocab)}; Cw = np.stack([code(w) for w in vocab]); G = (Cw @ Cw.conj().T).real / P
  V = len(vocab); X = np.zeros((SMAX, len(OFFS), V), bool)
  for s, sl in enumerate(L):
    if sl is None: continue
    for j, o in enumerate(OFFS):
      for w in sl.sets[o]: X[s, j, ix[w]] = True
  NEG = -9.0
  H = np.where(X[..., :, None], G[None, None], NEG).max(2)                                   # (S, 5, V): max over x in set
  mu = np.where(X[None, None], H[:, :, None, None, :], NEG).max(-1)                          # (S, 5, S, 5)
  mu = np.where(mu <= NEG + 1, 0.0, mu)
  qm = np.zeros(V, bool); qm[[ix[w] for w in prob.qwords]] = True
  muq = np.where(qm[None, None], H, NEG).max(-1); muq = np.where(muq <= NEG + 1, 0.0, muq)   # (S, 5)
  for k, (a, b) in enumerate(PAIRS):
    out[k, :25] = mu[a, :, b, :].reshape(-1); out[k, 25:30] = muq[a]; out[k, 30:] = muq[b]
  return out


def keys(prob, L, a, b):
  sa, sb = L[a], L[b]; K = [f"A|{o}|{w}" for o in OFFS for w in sa.sets[o]] + [f"B|{o}|{w}" for o in OFFS for w in sb.sets[o]]
  if sa.given and sb.given and a != b: K += [f"BR|{w}" for w in prob.bwords.get((min(a, b), max(a, b)), ())]
  return K + [f"Q|{w}" for w in prob.qwords]


class Tree:
  """The transformation tree as a lookup table: counts[key] = per-label counts (none/add/sub/mul/div). Built by map (emit keys with
  labels) -> shuffle (group by key) -> reduce (sum); counts merge exactly in any order, so folds subtract."""
  def __init__(self, counts, prior, alpha=2.0): self.c, self.prior, self.alpha = counts, prior, alpha
  def evidence(self, K):
    lp = []
    for k in K:
      n = self.c.get(k)
      if n is None: continue
      lp.append(np.log((n + self.alpha * self.prior) / (n.sum() + self.alpha)))
    return (np.mean(lp, 0) if lp else np.log(self.prior))[1:].astype(np.float32)          # (4,) ops only


def gold_steps(prob):
  """Gold steps as (slot a, slot b, op) in topological order; None if the problem does not fit the layout."""
  if prob.ng > NG or len(prob.rel) > NR or prob.ng == 0: return None
  where = {v: k for k, v in enumerate(prob.gv)}; out = []
  for k, x in enumerate(prob.rel):
    if len(x["args"]) != 2: return None
    out.append((where[x["args"][0]], where[x["args"][1]], x["op"])); where[x["result"]] = NG + k
  return out


def trajectory(prob, steps):
  res = []; L = layout(prob, res)
  for k, (a, b, op) in enumerate(steps):
    s = result_slot(L[a], L[b], op, k)
    if s.val is None: return None
    res.append(s); L = layout(prob, res)
  return L


def states(prob, steps):
  """Teacher-forced states: (k, avail mask (NP_,), target (NP_, 4)): valid = every not-yet-done gold step whose operands exist."""
  out = []
  for k in range(len(steps)):
    avail = set(range(prob.ng)) | {NG + j for j in range(k)}
    am = np.array([a in avail and b in avail for a, b in PAIRS]); Y = np.zeros((NP_, 4), bool)
    for j in range(k, len(steps)):
      a, b, op = steps[j]
      if a in avail and b in avail:
        Y[PAIRS.index((a, b)), OPS.index(op)] = True
        if op in ("add", "mul"): Y[PAIRS.index((b, a)), OPS.index(op)] = True
    out.append((k, am, Y))
  return out


def label_of(Y, p):
  ops = np.where(Y[p])[0]; return 0 if len(ops) == 0 else 1 + int(ops[0])


def build_tree(probs, cache):
  """MAP over the given problems' teacher-forced states -> per-key label counts (REDUCE = sum)."""
  counts = collections.defaultdict(lambda: np.zeros(5, np.float64)); lab = np.zeros(5)
  for i in probs:
    prob, steps, L, ST = cache[i]
    for k, am, Y in ST:
      for p in np.where(am)[0]:
        a, b = PAIRS[p]; l = label_of(Y, p); lab[l] += 1
        for key in keys(prob, L, a, b): counts[key][l] += 1
  return dict(counts), lab


def tree_minus(full, part):
  c = {k: v - part[0].get(k, 0) for k, v in full[0].items()}
  return {k: v for k, v in c.items() if v.sum() > 0}, full[1] - part[1]


def problem_arrays(prob, L, tree):
  """Per-problem inputs for the GPU forward: contents C, address stamps A (SMAX, P), bridge (10, P), question (P), MU (NP_, NMU),
  tree evidence ET (NP_, 4)."""
  C = np.zeros((SMAX, P), np.complex64); A = np.zeros((SMAX, P), np.complex64); TP = np.zeros(SMAX, np.float32)
  for s, sl in enumerate(L):
    if sl is not None: C[s] = sl.c; A[s] = STAMP[sl.pos]; TP[s] = sl.tpos
  ET = np.zeros((NP_, 4), np.float32)
  for p, (a, b) in enumerate(PAIRS):
    if L[a] is not None and L[b] is not None: ET[p] = tree.evidence(keys(prob, L, a, b))
  return dict(C=C, A=A, BR=prob.bridge, Q=prob.q, MU=mu_table(prob, L), ET=ET, TP=TP)


# Amendment D: DISTANCE ON THE LOG-10 CLOCK (scale), not the prime clock (identity). angle_j = OMEGA_j * log10(1 + |d|): smooth in
# log-distance (near distances are neighbours), periods 0.5..8 decades; the ORDER (a before / after b) binds a frozen sign code.
OMEGA = (2 * np.pi / (0.5 * 2.0 ** ((np.arange(P) % 5)))).astype(np.float32) * (1 + (np.arange(P) // 5) % 3).astype(np.float32) / 3.0
_ro = np.random.default_rng(SEED + 13); ORDER = np.exp(1j * _ro.uniform(-np.pi, np.pi, (2, P))).astype(np.complex64)
def logd_code(d):
  return (ORDER[int(d > 0)] * np.exp(1j * OMEGA * np.log10(1 + abs(d)))).astype(np.complex64)


def stop_ok(prob, L, used, nres):
  """Every given used and exactly one result unconsumed."""
  if nres == 0 or not all(used[k] for k in range(prob.ng)): return False
  return sum(1 for k in range(nres) if not used[NG + k]) == 1


def decode(prob, tree, score_fn, beam=8, steps_force=None):
  """Beam search with the exact executor. score_fn(list of arrays dicts, avail masks) -> (n, NP_, 4) scores. Returns (answer,
  consistent, finished). steps_force: follow these steps (witness W1)."""
  B = [(0.0, [], np.zeros(SMAX, bool), [])]            # (logscore, results, used, steps)
  fin = []
  for t in range(NR):
    if not B: break
    if steps_force is not None:
      if t >= len(steps_force): break
      lp, res, used, st = B[0]; a, b, op = steps_force[t]; cand = [(0.0, (a, b, op), 0)]; Bn = [(lp, res, used, st)]
    else:
      Ls = [layout(prob, res) for _, res, _, _ in B]
      arrs = [problem_arrays(prob, L, tree) for L in Ls]
      ams = [np.array([L[a] is not None and L[b] is not None for a, b in PAIRS]) for L in Ls]
      S = score_fn(arrs, ams); cand = []; Bn = B
      for j, (s, am) in enumerate(zip(S, ams)):
        s = np.where(am[:, None], s, -1e9); flat = s.reshape(-1); lse = np.logaddexp.reduce(flat[flat > -1e8])
        for q in np.argsort(-flat)[:beam]:
          if flat[q] < -1e8: break
          p, o = divmod(int(q), 4); cand.append((float(flat[q] - lse), (PAIRS[p][0], PAIRS[p][1], OPS[o]), j))
    nb = []
    for dl, (a, b, op), j in cand:
      lp, res, used, st = Bn[j]; L = layout(prob, res)
      if len(res) >= NR: continue
      s = result_slot(L[a], L[b], op, len(res))
      if s.val is None: continue
      u = used.copy(); u[a] = True; u[b] = True
      item = (lp + dl, res + [s], u, st + [(a, b, op)])
      if stop_ok(prob, layout(prob, item[1]), u, len(item[1])): fin.append(item)
      nb.append(item)                                   # Amendment B: a finished branch may also continue (later steps can reuse)
    B = sorted(nb, key=lambda x: -x[0])[:beam]
  if steps_force is not None: fin = [it for it in fin if len(it[3]) == len(steps_force)]
  pool = fin if fin else B
  if not pool: return None, False, False
  def ans(it):
    res, u = it[1], it[2]; op_ = [k for k in range(len(res)) if not u[NG + k]]
    return res[op_[-1]].val if op_ else res[-1].val
  def cons(it): return all(s.val >= 0 for s in it[1]) and ans(it).denominator == 1
  best = max(pool, key=lambda it: (cons(it), it[0] / len(it[3])))   # Amendment B: mean step log-probability
  return ans(best), cons(best), bool(fin)


ROLES = [f"A|{o}" for o in OFFS] + [f"B|{o}" for o in OFFS] + ["BR", "Q"]
_rr = np.random.default_rng(SEED + 7)
ROLEC = {r: np.exp(1j * _rr.uniform(-np.pi, np.pi, P)).astype(np.complex64) for r in ROLES}
LABC = np.exp(1j * _rr.uniform(-np.pi, np.pi, (5, P))).astype(np.complex64)


class TreeSK:
  """Amendment C: the SINGLE-KEY word tree. One entry per WORD: a role-free label count (every occurrence pools) and a phasor
  memory mem_w = sum over occurrences of ROLE(r) * LABEL(op) over the four OPS only (roles bound on the fly, never a key; 'none',
  232k occurrences, would bury the ops in crosstalk: the bus-capacity limit). A role-specific read unbinds conj(ROLE(r)) * mem_w,
  cleaned up against the frozen op codes; 'none' is scaled from the word's pooled ratio; the child is shrunk toward the word's
  pooled counts, which shrink toward the label prior. Built from the map -> shuffle -> reduce counts; linear, so folds subtract."""
  def __init__(self, counts, prior, alpha=2.0):
    W = collections.defaultdict(lambda: np.zeros(5)); M = collections.defaultdict(lambda: np.zeros(P, np.complex64))
    for k, n in counts.items():
      r, w = k.rsplit("|", 1); W[w] += n; m = n.copy(); m[0] = 0
      M[w] += (ROLEC[r][None, :] * LABC * m[:, None].astype(np.float32)).sum(0)
    self.W, self.M, self.prior, self.alpha = dict(W), dict(M), prior, alpha
  def evidence(self, K):
    lp = []
    for k in K:
      r, w = k.rsplit("|", 1); n = self.W.get(w)
      if n is None: continue
      pooled = (n + self.alpha * self.prior) / (n.sum() + self.alpha)
      c = np.maximum(((self.M[w] * ROLEC[r].conj())[None, :] * LABC.conj()).real.mean(-1), 0).astype(np.float64)
      c[0] = pooled[0] * max(c[1:].sum(), 1) / max(pooled[1:].sum(), 1e-9)
      lp.append(np.log((c + self.alpha * pooled) / (c.sum() + self.alpha)))
    return (np.mean(lp, 0) if lp else np.log(self.prior))[1:].astype(np.float32)

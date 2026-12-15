"""Prism Form 1 data prep (docs/V3_PRISM_FORM1_PREREG.md §2, §7-§12). CPU, zero weights. Static per problem -> computed once.
Nodes per problem (fixed slots, N = 88): 72 tokens | 5 mentions | 1 question | 10 pairs.
  tokens kept: mention windows (+-6) first, then question tokens, TMAX 72 (E4); vocab = train tokens seen >= 2 times (0 = UNK)
  off[m, t]   : prime-clock offset slot 0..12 (= signed offset -6..+6 to the mention's nearest token) or -1 (C2: stamp slot 7 + off)
  dig[m, p]   : the 12-digit register (positions 10^-4 .. 10^7; p = 4 is 10^0), digit or -1 (D1)
  r2 / r1     : train color vocab class (r2 unseen -> UNSEEN = C2; r1 unseen -> -2 = always wrong; pad -1)
  pairs       : combinations(range(n), 2) order (= the fixture's), label and mask; PB = Juliet's distinct pair bitmasks (<= 64)
  projectors  : band projectors (3, N, N) of the STRUCTURE graph (token-mention, token-question, question-mention, mention-pair),
                normalized Laplacian, decade bands (0.1, 1.0) as run_rel_dsl_pure (F1: they carry structure only)
Usage: python scripts/prep_prism_f1.py -> .cache/prism_f1_data.npz + .cache/prism_f1_proj.npy (memmap)"""
import os, sys, json, itertools, collections
os.environ.setdefault("DEV", "CPU")    # importing run_rel_dsl_pure builds its constants on the default device
import numpy as np
sys.path.insert(0, "scripts")
from run_rel_dsl_pure import BANDS

TMAX, MMAX, PMAX, KMAX = 72, 5, 10, 64
N = TMAX + MMAX + 1 + PMAX
QN = TMAX + MMAX                      # the question node's slot


def kept_tokens(r):
  T = len(r["toks"]); win = []
  for m in r["mentions"]:
    for i in m: win += range(max(0, i - 6), min(T, i + 7))
  order = list(dict.fromkeys(sorted(set(win)) + [t for t in range(r["q_tok"], T)]))
  return sorted(order[:TMAX])


def register(v):
  """12-digit register for a non-negative integer string (the fixture has integers only; D0)."""
  x = int(v); out = -np.ones(12, np.int8); s = str(x)
  assert len(s) <= 8, v
  for k, ch in enumerate(reversed(s)): out[4 + k] = int(ch)
  return out


def projectors(W, real):
  out = np.zeros((3, N, N), np.float32); idx = np.nonzero(real)[0]
  Wr = W[np.ix_(idx, idx)]; d = Wr.sum(1); di = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
  L = np.eye(len(idx)) - di[:, None] * Wr * di[None, :]
  lam, U = np.linalg.eigh(L); band = np.digitize(lam, BANDS)
  for c in range(3):
    Uc = U[:, band == c]; out[c][np.ix_(idx, idx)] = Uc @ Uc.T
  return out


def main():
  rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]
  per = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
  wc = collections.Counter(); r2c = collections.Counter(); r1_of = {}
  for r in rows:
    if r["test"]: continue
    for t in kept_tokens(r): wc[r["toks"][t]] += 1
    for a, b in zip(r["r1"], r["r2"]): r2c[b] += 1; assert r1_of.setdefault(b, a) == a   # each r2 color has one r1 parent
  vocab = {w: k + 1 for k, w in enumerate(sorted(w for w, c in wc.items() if c >= 2))}
  r2v = {c: k for k, c in enumerate(sorted(r2c))}; C2 = len(r2v)
  r1v = {c: k for k, c in enumerate(sorted(set(r1_of.values())))}; C1 = len(r1v)
  SUB = np.zeros((C1, C2 + 1), np.float32)
  for c, k in r2v.items(): SUB[r1v[r1_of[c]], k] = 1.0
  n = len(rows)
  D = dict(tok=np.zeros((n, TMAX), np.int32), tmask=np.zeros((n, TMAX), np.float32), off=-np.ones((n, MMAX, TMAX), np.int8),
           qmask=np.zeros((n, TMAX), np.float32), mmask=np.zeros((n, MMAX), np.float32), dig=-np.ones((n, MMAX, 12), np.int8),
           r2=-np.ones((n, MMAX), np.int32), r1=-np.ones((n, MMAX), np.int32), pmem=np.zeros((n, PMAX, 2), np.int32),
           pmask=np.zeros((n, PMAX), np.float32), plab=np.zeros((n, PMAX), np.float32), PB=np.zeros((n, KMAX, PMAX), np.float32),
           PBm=np.zeros((n, KMAX), np.float32), jul=np.zeros(n, np.float32), test=np.zeros(n, np.int8))
  proj = np.lib.format.open_memmap(".cache/prism_f1_proj.npy", mode="w+", dtype=np.float32, shape=(n, 3, N, N))
  for k, r in enumerate(rows):
    keep = kept_tokens(r); ti = {t: j for j, t in enumerate(keep)}; M = len(r["values"])
    D["tok"][k, :len(keep)] = [vocab.get(r["toks"][t], 0) for t in keep]; D["tmask"][k, :len(keep)] = 1
    D["qmask"][k, :len(keep)] = [float(t >= r["q_tok"]) for t in keep]; D["mmask"][k, :M] = 1; D["test"][k] = r["test"]
    W = np.zeros((N, N)); real = np.zeros(N, bool); real[:len(keep)] = True; real[TMAX:TMAX + M] = True; real[QN] = True
    for m, ms in enumerate(r["mentions"]):
      D["dig"][k, m] = register(r["values"][m])
      D["r2"][k, m] = r2v.get(r["r2"][m], C2); D["r1"][k, m] = r1v.get(r["r1"][m], -2)
      for t in keep:
        o = min((t - i for i in ms), key=abs)
        if abs(o) <= 6: D["off"][k, m, ti[t]] = o + 6; W[ti[t], TMAX + m] = W[TMAX + m, ti[t]] = 1
      W[QN, TMAX + m] = W[TMAX + m, QN] = 1
    for t in keep:
      if t >= r["q_tok"]: W[ti[t], QN] = W[QN, ti[t]] = 1
    for p, (a, b, y) in enumerate(r["pairs"]):
      D["pmem"][k, p] = (a, b); D["pmask"][k, p] = 1; D["plab"][k, p] = y; real[QN + 1 + p] = True
      for x in (a, b): W[QN + 1 + p, TMAX + x] = W[TMAX + x, QN + 1 + p] = 1
    proj[k] = projectors(W, real)
    if per[k]["juliet"]:
      z = np.load(f".cache/prism_f1_juliet/{k}.npz"); masks = sorted(set(int(x) for x in z["sig_pairs"]))
      assert len(masks) <= KMAX, (k, len(masks))
      for j, mk in enumerate(masks): D["PB"][k, j] = [(mk >> p) & 1 for p in range(PMAX)]; D["PBm"][k, j] = 1
      D["jul"][k] = 1
  proj.flush()
  np.savez(".cache/prism_f1_data.npz", SUB=SUB, C2=C2, C1=C1, V=len(vocab) + 1,
           r2_colors=np.array(sorted(r2v)), **D)
  print(f"problems {n} | vocab {len(vocab) + 1} | C2 {C2} (+UNSEEN) C1 {C1} | juliet {int(D['jul'].sum())} | "
        f"max PB {int(D['PBm'].sum(1).max())} | tokens/problem median {np.median(D['tmask'].sum(1)):.0f}")


if __name__ == "__main__":
  main()

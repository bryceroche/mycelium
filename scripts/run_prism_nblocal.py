"""Prism Form 1 — NB-LOCAL (docs/V3_PRISM_FORM1_PREREG.md §2 arms, B5, D2). CPU, zero learned weights (count statistics).
The SAME Juliet selection as F1 (argmax over all label states of sum_i log p_i(r2 color) + sum_pairs log p(pair label)), scored by:
  round-2 NB: multinomial NB (Laplace 1) over FNF round-2 classes (prep vocab; UNSEEN class gets the floor), features = the probe's
              words within +-6 of every mention token, 'q:1', 'dec:k', plus D2's exact numeral 'val:<v>'
  pair NB   : audit_text_pairs.pair_feats (distance, same sentence, words between, decade pair, question) plus D2's 'val:<a>' 'val:<b>'
F1-ROLE anchor (B5): NB's round-1 accuracy on FNF = the LARGER of (a) the round-2 NB's subtree sum and (b) a direct round-1 NB on the
same features (the conservative anchor; chosen before either number exists).
Usage: python scripts/run_prism_nblocal.py -> docs/artifacts/prism_nblocal.json"""
import os, sys, json, math, collections
os.environ.setdefault("DEV", "CPU")
import numpy as np
sys.path.insert(0, "scripts")
from audit_text_pairs import toks_of, pair_feats, sentences_end

PMAX = 10


def mention_feats(r, toks, m, last):
  out = collections.Counter(); idx = set(r["mentions"][m])
  for i in idx:
    for t in range(max(0, i - 6), min(len(toks), i + 7)):
      if t not in idx and toks[t][2].isalpha(): out["w:" + toks[t][2]] += 1
    if toks[i][0] >= last: out["q:1"] = 1
  v = int(r["values"][m]); out["dec:" + str(len(str(v)) - 1)] = 1; out["val:" + str(v)] = 1
  return out


class NB:
  def __init__(self, X, y, ncls):
    self.cls = collections.Counter(y); self.cnt = collections.defaultdict(collections.Counter); self.V = set(); self.ncls = ncls
    for x, c in zip(X, y):
      for k, n in x.items(): self.cnt[c][k] += n; self.V.add(k)
    self.tot = {c: sum(self.cnt[c].values()) for c in self.cls}; self.N = len(y)

  def logpost(self, x):
    s = np.full(self.ncls, -1e9)
    for c in self.cls:
      s[c] = math.log(self.cls[c] / self.N) + sum(n * math.log((self.cnt[c][k] + 1) / (self.tot[c] + len(self.V))) for k, n in x.items() if k in self.V)
    m = s.max(); return s - (m + math.log(np.exp(s - m).sum()))


def main():
  rows = [json.loads(l) for l in open(".cache/prism_f1_fixture.jsonl")]; D = np.load(".cache/prism_f1_data.npz")
  per = {x["i"]: x for x in json.load(open("docs/artifacts/prism_juliet.json"))["per"]}
  C2, C1 = int(D["C2"]), int(D["C1"]); SUB = D["SUB"]; cmap = {int(c, 16): k for k, c in enumerate(D["r2_colors"])}
  MF, PF_ = {}, {}
  for i, r in enumerate(rows):
    toks = toks_of(r["text"]); last = sentences_end(r["text"]); n = len(r["values"])
    MF[i] = [mention_feats(r, toks, m, last) for m in range(n)]
    PF_[i] = []
    for a, b, y in r["pairs"]:
      f = pair_feats(r["text"], toks, r["mentions"][a], r["mentions"][b], r["values"][a], r["values"][b], last) or collections.Counter()
      f["val:" + r["values"][a]] += 1; f["val:" + r["values"][b]] += 1; PF_[i].append(f)
  tr = [i for i in range(len(rows)) if not D["test"][i]]; te = [i for i in range(len(rows)) if D["test"][i]]
  X2 = [MF[i][m] for i in tr for m in range(len(rows[i]["values"]))]; y2 = [int(D["r2"][i, m]) for i in tr for m in range(len(rows[i]["values"]))]
  y1 = [int(D["r1"][i, m]) for i in tr for m in range(len(rows[i]["values"]))]
  nb2, nb1 = NB(X2, y2, C2 + 1), NB(X2, y1, C1)
  Xp = [PF_[i][p] for i in tr for p in range(len(rows[i]["pairs"]))]; yp = [rows[i]["pairs"][p][2] for i in tr for p in range(len(rows[i]["pairs"]))]
  nbp = NB(Xp, yp, 2)
  r1a = r1b = r2c = nm = 0; S, Y = [], []; ok = {}
  for i in te:
    n = len(rows[i]["values"]); lp = np.stack([nb2.logpost(MF[i][m]) for m in range(n)])
    for m in range(n):
      t2, t1 = int(D["r2"][i, m]), int(D["r1"][i, m]); nm += 1
      r2c += int(lp[m].argmax() == t2); r1a += int((np.exp(lp[m]) @ SUB.T).argmax() == t1); r1b += int(nb1.logpost(MF[i][m]).argmax() == t1)
    lo = np.array([nbp.logpost(PF_[i][p])[1] - nbp.logpost(PF_[i][p])[0] for p in range(len(rows[i]["pairs"]))])
    S += list(lo); Y += [rows[i]["pairs"][p][2] for p in range(len(rows[i]["pairs"]))]
    if per[i]["juliet"]:
      z = np.load(f".cache/prism_f1_juliet/{i}.npz")
      cls = np.vectorize(lambda c: cmap.get(int(c), C2))(z["sig_r2"]); lpf = np.maximum(lp, -50.0)
      s = lpf[np.arange(n)[None, :], cls].sum(-1)
      lw, lu = -np.logaddexp(0, -lo), -np.logaddexp(0, lo)
      bits = (z["sig_pairs"][:, None] >> np.arange(len(lo))[None, :]) & 1
      s = s + (bits * lw + (1 - bits) * lu).sum(-1)
      ok[i] = str(z["values"][z["sig_value"][s.argmax()]]) == rows[i]["gold"]
  S, Y = np.array(S), np.array(Y); o = np.argsort(S); rk = np.empty(len(S)); rk[o] = np.arange(1, len(S) + 1); npos = Y.sum()
  out = dict(ans=round(float(np.mean(list(ok.values()))), 4), ans_n=len(ok), r2_acc=round(r2c / nm, 4),
             r1_acc_subtree=round(r1a / nm, 4), r1_acc_direct=round(r1b / nm, 4), r1_anchor=round(max(r1a, r1b) / nm, 4),
             F1_ROLE_bar=round(max(r1a, r1b) / nm + 0.040, 4), pair_auc=round(float((rk[Y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(Y) - npos))), 4),
             F1_ANS_bar=round(float(np.mean(list(ok.values()))) + 0.020, 4), ans_per={str(k): bool(v) for k, v in ok.items()})
  print(json.dumps({k: v for k, v in out.items() if k != "ans_per"}, indent=1))
  json.dump(out, open("docs/artifacts/prism_nblocal.json", "w"))


if __name__ == "__main__":
  main()

"""Knot keys (docs/V3_PRISM_KNOTS_PREREG.md) for one fixture row: per mention, OVER-UNDER (side-tagged window words, exact +-1/+-2
tokens) and CROSSING (bridge words to the nearest number on each side, bridge key, neighbour decade, unit match) counters."""
import collections
from audit_text_pairs import toks_of
isnum = lambda w: w[0].isdigit()


def knot_feats(r):
  toks = toks_of(r["text"]); W = [t[2] for t in toks]; nums = [k for k, w in enumerate(W) if isnum(w)]; ou, cr = [], []
  unit = lambda x: next((W[k] for k in range(x + 1, min(len(W), x + 4)) if W[k].isalpha()), None)
  for m in range(len(r["values"])):
    idx = set(r["mentions"][m]); a, c = collections.Counter(), collections.Counter()
    for x in sorted(idx):
      for t in range(max(0, x - 6), min(len(W), x + 7)):
        if t not in idx and W[t].isalpha(): a[("wl:" if t < x else "wr:") + W[t]] += 1
      for o in (-2, -1, 1, 2):
        if 0 <= x + o < len(W): a[f"p{o:+d}:" + ("#" if isnum(W[x + o]) else W[x + o])] += 1
      for side, nb in (("l", max((k for k in nums if k < x and k not in idx), default=None)),
                       ("r", min((k for k in nums if k > x and k not in idx), default=None))):
        if nb is None: c[f"x{side}:none"] += 1; continue
        lo, hi = (nb, x) if nb < x else (x, nb); br = W[lo + 1:hi]
        if len(br) > 6: c[f"x{side}:far"] += 1
        else:
          for w in br: c[f"x{side}:" + w] += 1
          if len(br) <= 3: c[f"x{side}b:" + "_".join(br)] += 1
        c[f"x{side}d:{len(W[nb].replace(',', '').split('.')[0]) - 1}"] += 1
        ux, un = unit(x), unit(nb); c[f"um:{side.upper()}:{int(ux is not None and ux == un)}"] += 1
    ou.append(a); cr.append(c)
  return ou, cr

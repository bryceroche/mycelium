"""Zero-GPU 8-Cell (U, M, S) & Shtuka-Leg Coupling Audit on Saved Step 3 Checkpoints.

Implements Claude's §6.4 audit (docs/V3_STEP3D_PREREG.md):
  - U (Understand): predicted operator == gold operator
  - M (Model):      both predicted pointers fall in gold valid sets (valid_A, valid_B)
  - S (Solve):      JulietSymbolicExecutor.execute_step() valid (always ~99.9% on emitted steps;
                    reduces hexagon to 2x2 in U x M!)

Computes 5 clean views to separate REAL shtuka-leg coupling (U x M) from positional shift/cascade:
  1. all_gold_steps    : all gold positions k=0..len(g)-1 (original read)
  2. emitted_pos       : positional emitted steps k < min(len(p), len(g)) (excludes early STOP)
  3. k0_only_all       : FIRST STEP ONLY (k = 0, n = 1,012 — ZERO prior cascade possible!)
  4. k0_2step_only     : FIRST STEP ONLY on 2-step problems (ZERO cascade AND minimal branch-order ambiguity!)
  5. prefix_exact      : step k conditioned on ALL prior steps 0..k-1 being exact (U=1 & M=1) — ZERO shift!
  6. leaf_aligned_k0   : predicted step 0 matched to the best leaf gold step (steps using no prior step 's')

Saves identical JSON artifacts to:
  - results/wave_v3_umsx_cells.json
  - docs/artifacts/wave_v3_umsx_cells.json (tracked in git for auditability)
"""
from __future__ import annotations
import collections
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from mycelium.wave_v3.gsm8k_mining import JulietSymbolicExecutor, load_gsmb_splits

RESULTS_DIR = Path("results")
TRACKED_ARTIFACT = Path("docs/artifacts/wave_v3_umsx_cells.json")
ARMS = (
  "S3_Ctrl_seed2026",
  "S3_Ctrl_seed2027",
  "S3_A_seed2026",
  "S3_A_seed2027",
  "S3_Arch_seed2028",
  "S3_Scratch_seed2026",
)


def _stats_2x2(n11: int, n10: int, n01: int, n00: int) -> Dict[str, object]:
  n = n11 + n10 + n01 + n00
  if n == 0:
    return {"n": 0}
  pu = (n11 + n10) / float(n)
  pm = (n11 + n01) / float(n)
  p11_obs = n11 / float(n)
  p11_ind = pu * pm
  pm_u1 = n11 / float(max(1, n11 + n10))
  pm_u0 = n01 / float(max(1, n01 + n00))

  # Haldane-Anscombe 0.5 correction only if a zero cell exists
  a, b, c, d = float(n11), float(n10), float(n01), float(n00)
  if min(a, b, c, d) == 0.0:
    a += 0.5; b += 0.5; c += 0.5; d += 0.5
  or_val = (a * d) / (b * c)
  se_log_or = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
  ci_lo = math.exp(math.log(or_val) - 1.96 * se_log_or)
  ci_hi = math.exp(math.log(or_val) + 1.96 * se_log_or)

  # Pearson chi-square (1 df) and mutual information in bits
  chi2 = (n * ((n11 * n00 - n10 * n01) ** 2)) / max(1.0, float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)))
  mi = 0.0
  for cnt, px, py in ((n11, pu, pm), (n10, pu, 1.0 - pm), (n01, 1.0 - pu, pm), (n00, 1.0 - pu, 1.0 - pm)):
    if cnt > 0 and px > 0 and py > 0:
      pxy = cnt / float(n)
      mi += pxy * math.log2(pxy / (px * py))

  return {
    "n": n,
    "n11_UM": n11,
    "n10_U_only": n10,
    "n01_M_only": n01,
    "n00_neither": n00,
    "P_U": round(pu, 4),
    "P_M": round(pm, 4),
    "P_UM_obs": round(p11_obs, 4),
    "P_UM_indep": round(p11_ind, 4),
    "lift_pts": round((p11_obs - p11_ind) * 100.0, 2),
    "P_M_given_U1": round(pm_u1, 4),
    "P_M_given_U0": round(pm_u0, 4),
    "odds_ratio": round(or_val, 2),
    "or_95ci": [round(ci_lo, 2), round(ci_hi, 2)],
    "chi2_1df": round(chi2, 2),
    "MI_bits": round(mi, 4),
  }


def _match_step(p_step, g_step) -> Tuple[int, int]:
  p_op, pa, pb = p_step
  g_op, va, vb = g_step
  u = 1 if p_op == g_op else 0
  # Also allow unordered commutative match check? Keep exact gold valid sets (matching step_ptr definition)
  m = 1 if (pa[1] in va.get(pa[0], ()) and pb[1] in vb.get(pb[0], ())) else 0
  return u, m


def _is_leaf_gold_step(g_step) -> bool:
  """True if gold step can execute at k=0 (has valid text/const pointers without needing prior step 's')."""
  _, va, vb = g_step
  a_ok = bool(va.get("t")) or bool(va.get("c"))
  b_ok = bool(vb.get("t")) or bool(vb.get("c"))
  return a_ok and b_ok


def evaluate_arm(arm: str, test_items: Sequence[Dict[str, object]]) -> Dict[str, object]:
  d = json.loads((RESULTS_DIR / f"wave_v3_step3_{arm}.json").read_text())
  preds = d["test_preds"]
  assert len(preds) == len(test_items)

  cells_all = collections.Counter()
  c_emit = collections.Counter()
  c_k0_all = collections.Counter()
  c_k0_2st = collections.Counter()
  c_k0_single_leaf = collections.Counter()
  c_prefix = collections.Counter()
  c_k0_leaf_aligned = collections.Counter()

  for pr, g in zip(preds, test_items):
    p_prog, g_prog, vals = pr["prog"], g["prog"], g["vals"]
    prior: List[float] = []
    prefix_ok = True

    # Leaf gold steps (those executable at k=0 without any prior step)
    leaf_gold = [gs for gs in g_prog if _is_leaf_gold_step(gs)]

    for k in range(len(g_prog)):
      g_st = g_prog[k]
      if k < len(p_prog):
        p_st = p_prog[k]
        u, m = _match_step(p_st, g_st)
        v_k, cert = JulietSymbolicExecutor.execute_step(p_st[0], p_st[1], p_st[2], vals, prior)
        s = 1 if cert.valid else 0
        prior.append(float(v_k) if (cert.valid and v_k is not None) else 0.0)
        c_emit[(u, m)] += 1
        if k == 0:
          c_k0_all[(u, m)] += 1
          if len(g_prog) == 2:
            c_k0_2st[(u, m)] += 1
          if len(leaf_gold) == 1:
            c_k0_single_leaf[(u, m)] += 1
          # Leaf-aligned k=0: match p_prog[0] to whichever leaf gold step has the best pointer/op match
          # (tie-break by pointer match first so we don't artificially correlate U with M!)
          if leaf_gold:
            best_u, best_m = max((_match_step(p_st, lg) for lg in leaf_gold), key=lambda um: (um[1], um[0]))
            c_k0_leaf_aligned[(best_u, best_m)] += 1
        if prefix_ok:
          c_prefix[(u, m)] += 1
        prefix_ok = prefix_ok and (u == 1 and m == 1)
      else:
        u, m, s = 0, 0, 0
        if k == 0:
          c_k0_all[(0, 0)] += 1
          if len(g_prog) == 2:
            c_k0_2st[(0, 0)] += 1
        prefix_ok = False
      cells_all[(u, m, s)] += 1

  def _pack(ctr: collections.Counter) -> Dict[str, object]:
    return _stats_2x2(ctr[(1, 1)], ctr[(1, 0)], ctr[(0, 1)], ctr[(0, 0)])

  tot_all = sum(cells_all.values())
  tot_emitted = sum(c_emit.values())
  s_valid_emitted = sum(v for (u, m, s), v in cells_all.items() if s == 1)
  return {
    "arm": arm,
    "all_gold_8cells": {f"U{u}M{m}S{s}": cells_all[(u, m, s)] for u in (1, 0) for m in (1, 0) for s in (1, 0)},
    "S_valid_on_emitted": round(s_valid_emitted / float(max(1, tot_emitted)), 5),
    "views_2x2_UM": {
      "all_gold_steps": _stats_2x2(
        cells_all[(1, 1, 1)] + cells_all[(1, 1, 0)],
        cells_all[(1, 0, 1)] + cells_all[(1, 0, 0)],
        cells_all[(0, 1, 1)] + cells_all[(0, 1, 0)],
        cells_all[(0, 0, 1)] + cells_all[(0, 0, 0)],
      ),
      "emitted_positional": _pack(c_emit),
      "k0_only_all": _pack(c_k0_all),
      "k0_2step_only": _pack(c_k0_2st),
      "k0_single_leaf_only": _pack(c_k0_single_leaf),
      "k0_leaf_aligned_ptr_first": _pack(c_k0_leaf_aligned),
      "prefix_exact_aligned": _pack(c_prefix),
    },
  }


def main() -> None:
  splits = load_gsmb_splits()
  test_items = splits["TEST"]
  out = {
    "description": "Zero-GPU 8-cell (U, M, S) & cascade-free Shtuka-leg (U x M) coupling audit on Step 3 TEST predictions (n=1,012)",
    "n_test_items": len(test_items),
    "arms": {},
  }
  for arm in ARMS:
    res = evaluate_arm(arm, test_items)
    out["arms"][arm] = res

  # Write both results/ (exact path requested by §6.4) and tracked docs/artifacts/
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  TRACKED_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
  payload = json.dumps(out, indent=2)
  (RESULTS_DIR / "wave_v3_umsx_cells.json").write_text(payload)
  TRACKED_ARTIFACT.write_text(payload)

  print("================ SHTUKA-LEG (U x M) CASCADE-FREE AUDIT ================")
  for arm in ("S3_Ctrl_seed2026", "S3_Ctrl_seed2027", "S3_A_seed2026", "S3_A_seed2027"):
    v = out["arms"][arm]["views_2x2_UM"]
    print(f"\n--- {arm} (S_valid_emitted={out['arms'][arm]['S_valid_on_emitted']:.4f}) ---")
    for vn in ("emitted_positional", "k0_only_all", "k0_2step_only", "k0_single_leaf_only", "k0_leaf_aligned_ptr_first", "prefix_exact_aligned"):
      s = v[vn]
      print(
        f"  {vn:26s} n={s['n']:4d} | P(U)={s['P_U']:.3f} P(M)={s['P_M']:.3f} | "
        f"P(M|U1)={s['P_M_given_U1']:.3f} vs P(M|U0)={s['P_M_given_U0']:.3f} | "
        f"OR={s['odds_ratio']:5.2f} {s['or_95ci']} | chi2={s['chi2_1df']:6.1f} | lift={s['lift_pts']:+5.2f} pts"
      )


if __name__ == "__main__":
  main()

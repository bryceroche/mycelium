"""Zero-GPU autopsy of the READY form (docs/V3_REL_DSL_READY_PREREG.md §4 'Next'): is the T256 bus read clean?
Re-runs forward() on CPU with the trained READY checkpoints, TRAIN fixed batch, recording intermediates per breath:
 (1) scale census: std of the wave content term vs the frozen-code terms (role + ready) on incident (v,f) pairs
 (2) hard cases: on derived vars whose gold set excludes the result factor, content-only argmax hit vs chance, per breath
 (3) bounce-back: var state vs its anchor*notebook (|<z, a>|/P), per breath
 (4) BUS SNR: for factor f, role r held by var v: does unbinding role r return v's packet?
     stage RAW   = bundle m_f * conj(rho_r)                     (honest bus)
     stage UNIT  = unit(m_f) * conj(rho_r)                      (magnitude discarded per plane)
     stage READ  = y_f * conj(rho_r)  (as built: after U_f and the anchor bind)
     reported: mean |<stage, t_v>|/P  (coherent recovery; a random unit phasor gives ~ 1/sqrt(P) = 0.0625)."""
import os, sys, json
os.environ["RD_FORM"] = "READY"; sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import numpy as np
from tinygrad import Tensor, dtypes
import run_rel_dsl_pure as M
from mycelium import rel_dsl as RD
from run_rel_dsl_pure import cmul, unit, phasor, refl, refl_adj, onehot, code_score, P, NB, SR, SI, KR, KI

def coh(ar, ai, br, bi):  # |<a, b>| / P per row, numpy complex
  a = ar + 1j * ai; b = br + 1j * bi; return np.abs((a * np.conj(b)).sum(-1)) / a.shape[-1]

def run(Pd, bt, ids, Pi):
  vf, vm, fo, fm, A, Rz, Mz, pm, tg, dv = bt
  B, V = vf.shape; F = fo.shape[1]; C = [A, Rz, Mz]
  rph = [phasor(Pd[f"rho{r}"]) for r in range(3)]; rr, ri = [a for a, _ in rph], [b for _, b in rph]
  er, ei = phasor(onehot(ids, RD.NID) @ Pd["theta"]); vr0, vi0 = cmul(er, ei, *phasor(onehot(vf, 4) @ Pd["flag"]))
  zr_, zi_ = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
  for r in range(3):
    br_, bi_ = cmul(er, ei, rr[r], ri[r]); zr_ = zr_ + C[r] @ br_; zi_ = zi_ + C[r] @ bi_
  fr0, fi0 = cmul(*unit(zr_, zi_), *phasor(onehot(fo, 4) @ Pd["op"])); x0r, x0i = vr0.cat(fr0, dim=1), vi0.cat(fi0, dim=1)
  def anchors(b):
    S = Pi[:, :M.n_bands_seen(b)].sum(1); return unit(S @ x0r, S @ x0i)
  known = (vf.cast(dtypes.int) % 2 == 1).cast(dtypes.float); kt = Tensor.zeros(B, V, dtype=dtypes.int)
  inc = ((A + Rz + Mz) > 0).cast(dtypes.float); pmf, dvf = pm.cast(dtypes.float), dv.cast(dtypes.float)
  zr, zi = vr0, vi0; tau = Pd["log_tau"].exp(); knr, kni = phasor(Pd["known"]); rec = []
  for b in range(NB):
    ar_, ai_ = anchors(b); avr, avi, afr, afi = ar_[:, :V], ai_[:, :V], ar_[:, V:], ai_[:, V:]
    kf = (inc * known.unsqueeze(1)).sum(-1, keepdim=True); nf = inc.sum(-1, keepdim=True)
    k_o = (kf - inc * known.unsqueeze(1)).transpose(1, 2); n_o = (nf - inc).transpose(1, 2)
    rdy = (k_o >= n_o - 0.5).cast(dtypes.float) * (n_o > 0.5).cast(dtypes.float); frac = k_o / n_o.maximum(1.0)
    ready_term = rdy * code_score(Pd, "rd_all") + frac * code_score(Pd, "rd_frac")
    oh = onehot(kt, NB + 1); sr, si = oh @ SR, oh @ SI
    kr, ki = cmul(knr, kni, sr, si); kn = known.unsqueeze(-1); kr, ki = kn * kr + (1 - kn), kn * ki
    tr_, ti_ = cmul(zr, zi, kr, ki)
    mr, mi = Tensor.zeros(B, F, P), Tensor.zeros(B, F, P)
    for r in range(3):
      br_, bi_ = cmul(tr_, ti_, rr[r], ri[r]); mr = mr + C[r] @ br_; mi = mi + C[r] @ bi_
    umr, umi = unit(mr, mi)
    yr, yi = unit(*cmul(*refl(Pd, "uf", umr, umi), afr, afi))
    gr, gi = Tensor.zeros(B, V, P), Tensor.zeros(B, V, P)
    for r in range(3):
      ur_, ui_ = cmul(yr, yi, rr[r], -ri[r]); Ct = C[r].transpose(1, 2); gr = gr + Ct @ ur_; gi = gi + Ct @ ui_
    kr2, ki2 = refl_adj(Pd, "up", KR.reshape(1, P), KI.reshape(1, P))
    cont, code = Tensor.zeros(B, V, F), Tensor.zeros(B, V, F); snr = {"RAW": [], "UNIT": [], "READ": []}
    tv = (tr_.numpy(), ti_.numpy()); Cn = [c.numpy() for c in C]
    for r in range(3):
      ur_, ui_ = cmul(yr, yi, rr[r], -ri[r]); a2r, a2i = cmul(ur_, ui_, kr2, -ki2)
      s = (tr_ @ a2r.transpose(1, 2) + ti_ @ a2i.transpose(1, 2)) * (1.0 / P); msk = (C[r].transpose(1, 2) > 0).cast(dtypes.float)
      cont = cont + s * msk; code = code + code_score(Pd, f"rb{r}") * msk
      for nm, (xr, xi) in {"RAW": (mr, mi), "UNIT": (umr, umi), "READ": (yr, yi)}.items():
        qr, qi = [t.numpy() for t in cmul(xr, xi, rr[r], -ri[r])]          # (B, F, P)
        bb, ff, vv = np.nonzero(Cn[r])                                        # (factor, var) holding role r
        snr[nm].append(coh(qr[bb, ff], qi[bb, ff], tv[0][bb, vv], tv[1][bb, vv]))
    code = code + ready_term; lg = (cont + code) * tau * pmf + (pmf - 1) * 1e4
    rec.append(dict(cont=cont.numpy(), code=code.numpy(), lg=lg.numpy(), snr={k: np.concatenate(v) for k, v in snr.items()},
                    bounce=coh(zr.numpy(), zi.numpy(), *[t.numpy() for t in cmul(avr, avi, kr, ki)])))
    zr, zi = unit(*cmul(*cmul(avr, avi, kr, ki), *refl(Pd, "uv", *unit(gr, gi))))
    ch = lg.argmax(-1); ohc = onehot(ch, F); miss = (inc * (1 - known).unsqueeze(1)).sum(-1)
    missc = (ohc * miss.unsqueeze(1)).sum(-1) - (1 - known); fire = (dvf > 0) & (known == 0) & (missc <= 0.5)
    kt = fire.where(b + 1, kt); known = fire.where(1.0, known)
  return rec

tr, sh, mi, de = RD.load_depth2(0.03125); out = {}
for seed in (0, 1):
  tag = f"PURE_READY_depth2c0.03125_s{seed}"; Z = np.load(f".cache/rel_dsl_{tag}_P.npz"); Pd0 = M.init_params(seed)
  assert set(Z.files) == set(Pd0), "ckpt key mismatch"; Pd = {k: Tensor(Z[k]) for k in Pd0}
  arrs, ids = RD.batch(tr, np.random.default_rng(10_000), fixed=True); Pi, Pm = M.extras(arrs, np.random.default_rng(1)); bt, idt = M.tens(arrs, ids)
  ref = M.forward(Pd, bt, idt, Pi, None).numpy()
  rec = run(Pd, bt, idt, Pi); assert np.abs(np.stack([r["lg"] for r in rec], 1) - ref).max() < 1e-3, "autopsy forward != trained forward"
  tg, dv, res, pm = arrs[8], arrs[9], arrs[5].transpose(0, 2, 1) > 0, arrs[7] > 0
  hard = dv & ~(tg & res).any(-1); rows = []
  for b, r in enumerate(rec):
    inc = pm & dv[..., None]; c, k = r["cont"][inc], r["code"][inc]
    cm = np.where(pm, r["cont"], -1e9); hit = (np.eye(cm.shape[-1], dtype=bool)[cm.argmax(-1)] & tg).any(-1)
    chance = (tg & pm).sum(-1) / np.maximum(pm.sum(-1), 1)
    rows.append(dict(breath=b, cont_std=float(c.std()), code_std=float(k.std()), cont_absmean=float(np.abs(c).mean()),
                     hard_n=int(hard.sum()), hard_cont_hit=float(hit[hard].mean()), hard_chance=float(chance[hard].mean()),
                     all_cont_hit=float(hit[dv].mean()), bounce=float(r["bounce"][dv].mean()),
                     **{f"snr_{k2}": float(v.mean()) for k2, v in r["snr"].items()}))
  out[tag] = rows
  print(tag); print(" b  cont_std code_std | hard(n) cont_hit chance | all_hit | bounce | SNR raw  unit  read")
  for x in rows: print(f" {x['breath']}  {x['cont_std']:.4f}  {x['code_std']:.4f}  | {x['hard_n']:3d} {x['hard_cont_hit']:.3f} {x['hard_chance']:.3f} | {x['all_cont_hit']:.3f} | {x['bounce']:.3f} | {x['snr_RAW']:.3f} {x['snr_UNIT']:.3f} {x['snr_READ']:.3f}")
json.dump(out, open("docs/artifacts/rel_dsl_bus_autopsy.json", "w"), indent=1)

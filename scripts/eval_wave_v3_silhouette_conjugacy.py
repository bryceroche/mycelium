"""Zero-GPU mechanism read (docs/V3_SILHOUETTE_PREREG.md §9): did S3-Sil's FREE per-type phases discover that inverse ops turn the
dial backward? Gauge-invariant form (a rotation common to all types is absorbed by the query projection): per plane,
c = cos((th+ + th-) - (th* + th/)). Conjugacy predicts mean c -> 1 for this pairing and not for the other two pairings
[(+,*)&(-,/), (+,/)&(-,*)]. Also reports how far the phases moved from their seeded init (no movement = uninformative)."""
import json, numpy as np
from tinygrad import Tensor
from mycelium.wave_v3.romeo_gsm import GSM8KPointerReader
P, M, T, D_ = 0, 1, 2, 3  # OP_TO_ID: + 0, - 1, * 2, / 3
def stat(th, a, b, c, d): return float(np.mean(np.cos((th[a] + th[b]) - (th[c] + th[d]))))
out = {}
for seed in (2026, 2027):
  ck = np.load(f"results/wave_v3_step3_S3_Sil_seed{seed}.npz")
  Tensor.manual_seed(seed); init = GSM8KPointerReader(mode="sil", in_mode="stu", dropout=0.20)  # same draw order as training
  r = {}
  for q in ("a", "b"):
    th = ck[f"sil_phi_{q}"]; th0 = getattr(init, f"sil_phi_{q}").numpy()
    r[q] = {"conjugate_pairing": stat(th, P, M, T, D_), "alt_pairing_1": stat(th, P, T, M, D_), "alt_pairing_2": stat(th, P, D_, M, T),
            "init_conjugate_pairing": stat(th0, P, M, T, D_),
            "mean_abs_move_rad": float(np.mean(np.abs(np.angle(np.exp(1j * (th - th0))))))}
  out[seed] = r; print(seed, json.dumps(r, indent=1))
json.dump(out, open("docs/artifacts/wave_v3_silhouette_conjugacy.json", "w"), indent=1)

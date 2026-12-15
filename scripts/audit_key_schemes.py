"""Zero-GPU KEY-SCHEME READ (docs/V3_KEY_SCHEMES_PREREG.md): streaming entity keys under the bus's bind -> bundle -> unbind -> cleanup.
Keys for entities n = 0..N-1 (minted in order of discovery), P = 256 planes, unit phasors:
  random    uniform phases (seeded)
  prime     the BT's prime stamps (mycelium/wave_v3/pure_bt.prime_stamp_angles), entity n = slot n
  golden    Kronecker / golden family: plane j steps by frac(j * phi): angle(n, j) = 2 pi frac(n * frac(j * phi))
A trial: draw K distinct entities and K random role phasors; bus = sum_i role_i * key_{e_i}; for each i unbind conj(role_i) * bus and
clean up against all N keys by Re<., key>/P (phase-coherent, as the engine scores vs frozen codes); correct if argmax = e_i.
Also the pairwise table (max / rms |<k_n, k_m>|/P). Usage: python scripts/audit_key_schemes.py -> docs/artifacts/key_schemes.json"""
import sys, json, math
import numpy as np
sys.path.insert(0, ".")
from mycelium.wave_v3.pure_bt import prime_stamp_angles
P, PHI, TRIALS = 256, (1 + 5 ** 0.5) / 2, 2000
def keys(scheme, N):
  n = np.arange(N)[:, None]
  if scheme == "random": a = np.random.default_rng(20261214).uniform(0, 2 * np.pi, (N, P))
  elif scheme == "prime": a = prime_stamp_angles(N, P).astype(np.float64)
  else: a = 2 * np.pi * ((n * ((np.arange(1, P + 1) * PHI) % 1)) % 1)
  return np.exp(1j * a)
def pairwise(Kx):
  G = np.abs(Kx @ Kx.conj().T) / P; np.fill_diagonal(G, 0); N = len(Kx); return float(G.max()), float(np.sqrt((G ** 2).sum() / (N * (N - 1))))
def recall(Kx, K, rng):
  N = len(Kx); hit = 0; marg = []
  for _ in range(TRIALS):
    e = rng.choice(N, K, replace=False); R = np.exp(1j * rng.uniform(0, 2 * np.pi, (K, P)))
    bus = (R * Kx[e]).sum(0); U = R.conj() * bus                      # (K, P) unbound
    S = (U @ Kx.conj().T).real / P                                      # (K, N)
    hit += int((S.argmax(1) == e).sum()); s = np.sort(S, 1); marg += list(S[np.arange(K), e] - np.where(S.argmax(1) == e, s[:, -2], s[:, -1]))
  return hit / (TRIALS * K), float(np.median(marg))
out = {}
for N in (24, 64):
  for sc in ("random", "prime", "golden"):
    Kx = keys(sc, N); rng = np.random.default_rng(7 + N); row = dict(pairwise=pairwise(Kx), recall={})
    for K in [k for k in (2, 4, 6, 8, 12, 16, 24, 32, 48, 64) if k <= N]: row["recall"][K] = recall(Kx, K, rng)
    cap = max([K for K, (r, _) in row["recall"].items() if r >= 0.95], default=0); row["capacity95"] = cap
    out[f"N{N}_{sc}"] = row
    print(f"N={N} {sc:7s} pairwise max/rms {row['pairwise'][0]:.3f}/{row['pairwise'][1]:.3f} cap95 {cap:3d} |",
          " ".join(f"K{K}:{r:.3f}" for K, (r, _) in row["recall"].items()), flush=True)
json.dump(out, open("docs/artifacts/key_schemes.json", "w"), indent=1)

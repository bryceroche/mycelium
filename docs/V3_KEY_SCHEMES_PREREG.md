# Streaming entity keys: golden family vs random vs prime under the bus read (zero-GPU) -- PINNED 2026-12-14 before any read

Bryce's word (12-14). Exploratory pairwise read (conversation, unpinned; P 256): crosstalk max / rms at 64 keys = random 0.173 / 0.063,
prime stamps 0.334 / 0.178, golden family (plane j steps by frac(j phi)) 0.087 / 0.015; one golden angle on every plane = 1.000 (a global
phase: unusable). Pairwise is not the bus: after bind -> bundle -> unbind, the residual noise is the OTHER bound items scrambled by random
role phasors, whatever the key scheme; low key-key crosstalk can only help the cleanup step.

Read: `scripts/audit_key_schemes.py` (2000 trials per cell; N = 24 and 64 entities minted in discovery order; K bound pairs per bus;
cleanup by Re<.,key>/P argmax over all N keys). capacity95 = the largest K on the grid {2,4,6,8,12,16,24,32,48,64} with recall >= 0.95.
- **KW (VOID if broken):** the pairwise numbers reproduce the exploratory read above (within 0.005).
- **KB-1 GOLDEN BUYS BUS CAPACITY:** at N = 64, golden capacity95 >= 1.25 x random capacity95 (a grid step up or more). Prediction 30%
  (the bundle noise floor ~ sqrt(K/P) is scheme-blind).
- **KB-2 PRIME IS WORSE THAN RANDOM ON THE BUS:** at N = 64, prime capacity95 < random capacity95. Prediction 55%.
- Descriptive: recall curves and median margins, N = 24 and 64.
Scope: synthetic keys with random roles; not a trained model. Holding (relay concurs): the GPU retrain of NOBIAS with golden-family
stamps; the prime clock is named in the PURE BT ruling and the rel-DSL row is closed. A KB-2 PASS would be a flag on the clock, not a ruling.

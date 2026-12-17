# Prism couples: mixed doubles between Romeo-and-Juliet couples (zero-GPU instrument; pinned 12-17, before any read)

**Bryce's gut (12-17):** "four or five couples of Romeo and Juliet, each with their own frequency band, and map shuffle reduce
between them"; "mixed doubles ping pong with alternation, so you can't hit the ball twice in a row"; "the unet idea, expand and
collapse each breath cycle."

**Claude's reading (labelled):** a couple = a reader (Romeo) on one band of evidence + Juliet decoding its probabilities over the
problem's states. MAP: each couple reads and decodes alone. SHUFFLE: each couple's Juliet marginals go to the other couples as
soft evidence (the bridge rule: soft only), and the readers read again. REDUCE: Juliet sums the couples' log-probabilities. The
no-double-hit rule is the turbo-decoding / belief-propagation extrinsic rule; it is tested, not assumed. The U-Net breath is the
same game played by LEVEL: a coarse couple (the collapse, round-1 classes) and a fine couple (the expand, round-2 leaves) alternate.
The canyon census showed couples on the SAME evidence repeat one wave (READER~PARTS 0.84); these couples split by band or level.

## The instrument (scripts/audit_couples.py)
The knots instrument: sparse multinomial LR (sklearn, the measuring instrument), GroupKFold(5) by problem, Juliet as AF.ans_read.
Messages are Juliet vote marginals (per mention, over the couple's classes), appended as dense features. Train-side messages come
from out-of-fold probabilities (the weave's cross-fit convention). Each couple's C is chosen once, at round 1, by train
out-of-fold ANS over {0.03, 0.1, 0.3, 1}, and kept for later rounds.

**Band couples** (disjoint key sets, together = the CROSSING arm's keys):
- WIN: window words, question flag, decade, exact value. SENT: own-sentence words. ORDER: the OVER-UNDER keys. CROSS: the
  CROSSING keys.

**Level couples (the U-Net):** COARSE: all keys -> round-1 classes (Juliet scores states by their leaves' parents); FINE: all
keys -> round-2 leaves.

## Arms (each family separately; round 1 = map, then shuffle rounds; reduce = Juliet over the sum of the couples' log p)
- **JOINT** (the reference): one reader over all keys, fine head = the knots CROSSING arm (banked test ANS 0.1692; must
  reproduce within 0.002).
- **JOINT-ECHO:** the joint reader reads back its own Juliet marginal (the current weave's form), one round.
- **REDUCE:** round 1 only (map + reduce, no shuffle).
- **ECHO:** round 2, each couple reads every couple's marginals, its own included (one block per couple).
- **CROSS:** round 2, each couple reads only the OTHER couples' marginals.
- **TURBO:** round 3 after CROSS: the message from couple c to couple b is c's round-2 reader with b's block zeroed (what c says
  beyond what b told it). Compared with **CROSS-3** (round 3, plain CROSS messages) at equal depth.

## The fire rule
- **COUPLES GO:** the couples arm chosen by train out-of-fold ANS (over REDUCE / ECHO / CROSS / CROSS-3 / TURBO, both
  families) beats JOINT by >= +0.020 test ANS. That earns the GPU build (couples on the frozen-code reader).
- **NO:** under +0.010. **Else:** mixed; gut decides, labelled.
- **Descriptive (the ping-pong predictions, Claude's, labelled):** CROSS >= ECHO, and TURBO >= CROSS-3. Band couples vs level
  couples. JOINT-ECHO vs JOINT (does the current self write-back help on this instrument?). Gold-margin Spearman between the
  band couples at round 1 (do the bands make different mistakes?). Paired bootstrap SE for the chosen arm vs JOINT.

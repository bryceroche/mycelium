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

## VERDICT (12-17): COUPLES NO by the rule (chosen level/ECHO +0.0085, SE 0.0116); the U-Net level couples beat JOINT on every arm
JOINT (the reference) re-ran at 0.1709 test (banked 0.1692; within the pinned 0.002; one problem of 585). JOINT-ECHO: identical
to JOINT on train and test (0.1571 / 0.1709).

| family / arm | train OOF ANS | test ANS | vs JOINT (paired SE) |
|---|---|---|---|
| band REDUCE (map only) | 0.1293 | 0.1197 | -0.051 (0.013) |
| band ECHO | 0.1509 | 0.1470 | -0.024 (0.012) |
| band CROSS | 0.1452 | 0.1419 | -0.029 (0.013) |
| band CROSS-3 | 0.1430 | 0.1436 | -0.027 (0.012) |
| band TURBO | 0.1430 | 0.1419 | -0.029 (0.012) |
| level REDUCE (coarse + fine vote, no shuffle) | 0.1632 | 0.1812 | +0.010 (0.012) |
| **level ECHO (train-chosen)** | **0.1676** | **0.1795** | **+0.0085 (0.0116)** |
| level CROSS | 0.1654 | 0.1846 | +0.014 (0.012) |
| level CROSS-3 | 0.1645 | 0.1846 | +0.014 (0.012) |
| level TURBO | 0.1637 | 0.1829 | +0.012 (0.013) |
Band couples' solo maps (test): WIN 0.115, SENT 0.101, ORDER 0.111, CROSS 0.080. Level maps: COARSE 0.127 (Juliet over parents
only), FINE 0.171 (= JOINT). Band gold-margin Spearman: 0.57-0.80 (WIN~ORDER 0.80 highest, SENT~CROSS 0.57 lowest).
- **NO by the rule:** the train-chosen arm (level ECHO) is +0.0085 over JOINT, under +0.010. Test values of other arms were
  printed and are not chosen from.
- **Band couples lose to one joint reader on every arm (-0.024 to -0.051).** Splitting the evidence costs more than the shuffle
  recovers. The bands do make partly different mistakes (margin correlations 0.57-0.80, vs 0.84 for READER~PARTS), and every
  shuffle lifts the vote over map-only (+0.02 to +0.03), but a linear reader that sees all bands at once already combines them.
- **The U-Net level couples beat JOINT on all five arms (+0.009 to +0.014).** Most of it needs no shuffle: adding the coarse
  couple's vote (Juliet scoring states by their parents) to the fine reader gives +0.010 alone. The coarse level is a second
  opinion the fine head does not give itself: same text, a coarser question.
- **The ping-pong predictions (Claude's, labelled), scored:** CROSS >= ECHO holds for level couples on test (0.1846 vs 0.1795)
  and fails for band couples (0.1419 vs 0.1470); train OOF prefers ECHO in both families. TURBO >= CROSS-3 fails in both
  (equal or lower).
- **JOINT-ECHO = JOINT exactly: most likely mechanism, not verified (Claude, labelled):** a reader reading back only its own Juliet's marginal
  raises the leaves of the state Juliet already chose, so the chosen state stays chosen: self-echo sharpens, it cannot change a
  decision. The no-double-hit rule, literally. (Unverified: a refit could in principle move a few argmaxes; a direct check of
  the message weights is queued before this is cited.) The weave's write-back gains (F2 passes 2-3) need something new in the message
  (cross-fit out-of-fold differences, other passes), not echo alone.
- **Claude's gut (labelled):** the level couple is the live thread: a coarse Juliet vote added to the fine reader (+0.010 on the
  instrument, consistent across all five level arms) costs one more head on the GPU reader. It is pinned with the reader's next
  form rather than fired alone, since one arm under the bar does not earn a GPU pair by itself.

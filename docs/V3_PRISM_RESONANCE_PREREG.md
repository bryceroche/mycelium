# Prism resonance: do two numbers' context bundles ring together when they share a step? (zero-GPU; pinned 12-17, before any read)

**Bryce's gut (12-17):** "we're missing a vibration or resonance."
**The relay (Neon):** bind A's frozen bundle with conj(B's): bundle_A ⊗ conj(bundle_B) checks shared units/nouns and complementary
cues in one Pure-BT operation, with no cross-join table.

**Claude's reading (labelled):**
- With frozen random phase codes, z_A ⊙ conj(z_B) has a coherent (ringing) component at exactly the features the two contexts
  share. A linear map over the bound product can weight any (feature of A, feature of B) pairing, as random features of their
  cross product, without storing the table.
- Four reads say the missing evidence is dataflow between mentions: the pair oracle +0.04, the lens census (about 3/4
  dataflow), two-trees, and the parts map (parts readable, conjunction not).

**What exists:**
- The text pair probe (12-15) used distance, same sentence, the words between, decades and the question flag. It reached AUC
  0.63-0.64 for "the two givens share a gold factor". It never compared the two mentions' CONTEXTS.
- Juliet's states carry a per-pair bitmask (sig_pairs: which given pairs share a factor in that state), and NB-LOCAL already scored
  it with a pair term.

**Theory lines served:**
- Binding to combine and conjugate unbind (the mirror rule).
- Composition happens between mentions.
- The alternation: Juliet proposes the wiring, and the pair reader scores it.

## The read (scripts/audit_resonance.py; sklearn LogisticRegression as the instrument; phase seeds 5 and 6; the F2 features)
**Unit:** a pair of given mentions in one problem. Label: they share a gold rel factor (rows' pairs). Same problems, same split.
**Pair arms (LR):**
- **TEXT:** the text probe's pair features (audit_text_pairs.pair_feats + val:a, val:b, as NB-LOCAL used them).
- **RES-S:** TEXT + three scalar resonances, Re<z_A, z_B> / P per lane (window, number, sentence). This is "the ring" as one
  number per lane.
- **RES-B:** TEXT + the bound product itself: Re and Im of z_A ⊙ conj(z_B) over all three lanes (6P = 6144), with A the earlier
  mention.

**Choices:**
- C in {0.001, 0.01, 0.1} by train out-of-fold AUC (GroupKFold(5) on problems; the folds are F2's).

**Juliet:**
- Each state's score = sum_i log p_i(fine leaf) + gamma * sum_pairs [bit log q + (1 - bit) log(1 - q)], with p from the F2 dump at
  pass 1 (out-of-fold on train, full fit on test) and q from the pair arm (out-of-fold on train, full fit on test).
- gamma in {0, 0.25, 0.5, 1, 2} is chosen by train ANS (train Juliet problems, out-of-fold inputs).
- The best arm is chosen by train ANS. Never chosen on test.
- **ORACLE (descriptive):** q = the gold pair label (0.999 / 0.001). This is the ceiling of the pair term over the F2 leaves.

## The fire rule (pinned now)
- **RING GO:** the train-chosen arm lifts test ANS by >= +0.020 over the F2 pass-1 reader (0.1316 / 0.1385) on both seeds. Next:
  pin a GPU form, with resonance pair messages in the weave and an ANS bar over F2.
- **NO RING:** RES-B pair AUC is under TEXT + 0.02 on both seeds. Resonance over the frozen bundles doesn't see wiring, and this
  form closes.
- **Anything else:** mixed. Reported, and decided by the gut, labelled.
- **Descriptive:**
  - pair AUC per arm (test);
  - the chosen C and gamma;
  - ORACLE ANS;
  - TEXT's AUC against the banked 0.632 (the NB form), as an instrument sanity check.

## VERDICT (12-17): NO RING on both seeds
| seed | reader ANS | TEXT AUC / ANS | RES-S AUC / ANS | RES-B AUC / ANS | train-chosen | ORACLE ANS (best gamma) |
|---|---|---|---|---|---|---|
| 5 | 0.1316 | 0.658 / 0.1299 | 0.662 / 0.1282 | 0.637 / 0.1299 | RES-B (-0.0017) | 0.1744 (+0.043) |
| 6 | 0.1385 | 0.658 / 0.1316 | 0.662 / 0.1333 | 0.620 / 0.1282 | RES-B (-0.0103) | 0.1795 (+0.041) |
- **NO RING:** RES-B's pair AUC is BELOW TEXT on both seeds (-0.021 / -0.039). The full bound product over the +-6 window bundles
  doesn't see wiring. RES-S adds +0.004 AUC on both seeds, which is noise for ANS. No arm lifts test ANS.
- **Instrument checks:**
  - TEXT reaches 0.658 as LR (the banked NB form had 0.632).
  - TEXT and RES-S chose C at the grid's top edge (0.1), RES-B at its bottom (0.001). Neither edge rescues a form whose pair AUC is
    already below or at TEXT.
- **A train/test asymmetry (descriptive):** RES-B's train out-of-fold ANS rose (seed 6: 0.126 -> 0.139 at gamma 1) while test fell.
  The likely cause is vocabulary. Frozen codes are drawn for every TRAIN word, so held-out train folds keep codes for words only
  they contain, while test-only words get none. The 6144-feature bound product leans on those rare words, and cross-validation
  flatters it.
- **The room is real:** the gold pair links are worth +0.041 to +0.043 ANS over the F2 leaves.
- **Bryce's gut after seed 5 (12-17): "choke up on the baseball bat."** Claude's reading (labelled): a shorter swing. The ring comes
  from the word or two touching each number (unit match, adjacent cue words), with a dozen features instead of 6144. Pinned next
  as its own read.

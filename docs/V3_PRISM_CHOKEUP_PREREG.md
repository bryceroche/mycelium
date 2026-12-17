# Prism choke-up: the short-swing pair read (zero-GPU; pinned 12-17, before any read)

**Bryce's gut (12-17): "choke up on the baseball bat."**
**Claude's reading (labelled):** contact over power. The resonance read's big swing (6144 bound features over +-6 windows) fell
below text (AUC 0.637 / 0.620 vs 0.658), and a vocabulary asymmetry flattered it in cross-validation. The short swing lets the ring
come from the word or two touching each number, with a handful of common features. The ledger's tie applies: with frozen codes,
Re<z_A, z_B> IS the shared-feature count (counts and frozen phases are twins), so the short-window ring is read here as its exact
count twin.

## The read (scripts/audit_chokeup.py; same units, labels, folds, C grid, gamma grid and Juliet scoring as the resonance read)
- **TEXT:** as in the resonance read.
- **CHOKE:** TEXT + short-swing features (A = the earlier mention, first occurrence):
  - **Unit match:** the first alphabetic token after A vs after B: um:1 if equal, else um:0.
  - **Adjacent cues:** for w in {each, per, every, times, twice, half, left, more, less, total, cost, costs, of, for, than}: cA:w
    if w is within +-2 tokens of A, cB:w likewise.
  - **Short-window ring:** the number of alphabetic words shared between the +-2 windows of A and B, bucketed 0 / 1 / 2+.
- **Choices:** C and gamma are chosen on train, and the arm by train ANS, as in the resonance read. The features don't depend on the
  phase seed, so the seeds differ only through the F2 leaves.

## The fire rule (pinned now)
- **RING GO:** the train-chosen arm lifts test ANS by >= +0.020 over the F2 pass-1 reader on both seeds. A GPU form is pinned next.
- **NO RING:** CHOKE pair AUC is under TEXT + 0.02. The short swing doesn't see wiring either; the pair line from the text closes
  for now.
- **Anything else:** mixed. Reported, and decided by the gut, labelled.

## VERDICT (12-17): NO RING
| seed | reader ANS | TEXT AUC / ANS | CHOKE AUC / ANS | train-chosen |
|---|---|---|---|---|
| 5 | 0.1316 | 0.658 / 0.1299 | 0.665 / 0.1333 | CHOKE (+0.0017) |
| 6 | 0.1385 | 0.658 / 0.1316 | 0.665 / 0.1350 | TEXT (-0.0068) |
- **NO RING:** CHOKE adds +0.007 pair AUC over TEXT (the bar is +0.02). No arm lifts ANS by the bar; the chosen arm sits at +0.002 /
  -0.007.
- **The short swing beats the long one** (0.665 vs RES-B 0.637 / 0.620), as the gut said, but both stay near the text ceiling.
- **The pair line from the surface text closes for now.** Across five pair forms (NB 0.632, TEXT 0.658, RES-S 0.662, CHOKE 0.665,
  RES-B 0.62-0.64), "do these two numbers share a step" tops out near AUC 0.66 from local text. The gold links would be worth
  +0.04 ANS.

# Prism harvest: a word tree quarried from Llama's lookup table (zero-GPU instrument; pinned 12-17, before any read)

**Bryce (12-17):** harvest the world model and English comprehension from Llama OFFLINE to build out the two trees, never as part
of Mycelium proper.

**The ruling, flagged (Claude, recorded):** the Llama retirement ruling (10-31) forbids new Llama forward passes and keeps the
embedding table as a lookup the reader owns. An offline harvest of Llama's CONTEXTUAL states still needs forward passes, so it
waits for Bryce's explicit amendment. Proposed wording, for him to accept or change: "offline Llama forward passes are allowed
only to harvest frozen tree centroids, on text that contains no evaluation items; Llama never runs at Mycelium's runtime."
Contamination note: Llama has likely seen GSM8K, so a harvest over GSM8K text could carry memorised answers into the tree; the
amendment's text restriction is there for that. THIS read uses only the lookup table (no forward pass): compliant as written.

**A check run before this pin (12-17, banked here):** rare-leaf mentions do not use rarer words. Window words seen < 5 times in
train: < 30-example leaves 0.126, 30-100 0.123, >= 100 0.123; unseen 0.061 / 0.058 / 0.059. The tail is rare roles in ordinary
words. Single-word synonymy can still pool a rare role's few, differently-phrased examples: a modest bet.

## The read (scripts/audit_harvest.py; the knots instrument unchanged)
- **The word tree (frozen, harvested, then the table is dropped):** each word = the mean of Llama-3.2-1B embedding-table rows of
  its tokens (tokenized with a leading space, as in running text), L2-normalised. Leaves: KMeans(1024) fit on TRAIN-text words
  only (seed 0); the 1024 centroids merged by Ward into 256 and 64, so the three levels nest (coarse-to-fine). Test-only words are
  assigned to the nearest leaf centroid (label-free; they get a place in the tree, which a random code never gives them).
- **HARVEST:** the CROSSING arm's keys + for every word-bearing key (w:, s:, wl:, wr:, p-2..p+2:, xl:, xr:) three tree keys
  (its prefix + level + cluster id, e.g. w:c64:17). Bridge-phrase keys (xlb:, xrb:) are left as they are.
- **The fire rule:** **HARVEST GO:** >= +0.020 test ANS over CROSSING. **NO:** under +0.010. **Else:** mixed, gut, labelled.
- **Descriptive:** bands; tail problems; ANS on problems with any unseen window word; paired bootstrap SE.
- **Not gated on this read (Claude, agreeing with the relay):** the contextual form from the student reader of record (NMDB@30k,
  no Llama inside) is pinned next whatever this read shows: single-word clusters cannot test contextual meaning.

## The harvest amendment (Bryce, 12-17, recorded verbatim before any harvest run)
> "I meant we could harvest the world model and english comprehension from llama offline to build out the 2 trees not to include
> as part of mycelium proper." ... "right -- like a one time training run with llama to build the 2 Trees then throw it away"

Recorded as a narrow amendment to the Llama retirement ruling (10-31), with Claude's conditions (Bryce's to overrule):
1. **One time, offline:** Llama runs once to harvest frozen tree centroids; the harvested tree is saved and Llama is deleted from
   the path. Llama never runs at Mycelium's runtime, at train time or at test time.
2. **Train text only:** the harvest reads only TRAIN problems' text (never test or evaluation items), so no test problem's
   context is ever encoded by Llama.
3. **Addressed by surface keys:** at runtime a mention reaches the tree only through keys Mycelium computes itself (words, the
   crossing's bridge phrases), never through a Llama state of the test text. So each key's centroid is the mean of its Llama
   contextual states over its train contexts (a type-level harvest).
4. **Contamination stated, not hidden:** Llama has likely seen GSM8K, including test answers. Conditions 2 and 3 keep test text
   out of the harvest, but a centroid can still carry what Llama memorised about a phrase. Every harvest result is reported
   beside the lookup-only read (this one) and the student-reader read, never alone.
- Sequence: this lookup-table read first (running); the contextual harvest (GPU, Llama on train text) is pinned after it, with
  witnesses, as its own prereg amendment.

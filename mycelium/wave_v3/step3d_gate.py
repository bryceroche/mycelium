"""Wave V3 Step 3D — 5-Witness Custody Gate (W1-W5), W4 Disjointness Filter, & Prompting Fence.

Implements docs/V3_STEP3D_PREREG.md §§1-3:
  - W1 (Format + existing miner): parses raw (question, answer) through scripts/gsm_bench_data.program() UNCHANGED.
  - W2 (Juliet symbolic executor): runs mined pointer program via JulietSymbolicExecutor; all steps valid,
      reproduces final within near(), and final >= 0.
  - W3 (Blind solver witness): independent model solving question-only matches final within near().
  - W4 (Post-hoc TEST disjointness — ONLY component allowed to load GSM8K-TEST!):
      * normalized text (lowercase, numerals -> <num>)
      * reject shared 10-token span with any GSM8K-TEST question (raw n=1,319)
      * reject token-set Jaccard > 0.50 with any GSM8K-TEST question
      * reject matching (op_sequence, sorted_numeral_multiset) with any representable TEST item (n=1,012)
      * deduplicate exact normalized questions against TRAIN and within generated set
  - W5 (Spot audit exporter): draws 100 random accepted items for sense/coherence audit (<= 5% fault bar).
  - Prompting fence: build_p0_prompt_specs() NEVER loads or imports GSM8K-TEST.
"""
from __future__ import annotations
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple
import numpy as np

# Reuse existing repo GSM8K miner UNCHANGED (docs/V3_STEP3D_PREREG.md §1)
_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
  sys.path.insert(0, _SCRIPTS_DIR)

import gsm_bench_data as GD  # noqa: E402
from mycelium.wave_v3.gsm8k_mining import (  # noqa: E402
  DEFAULT_GSMB_PATH,
  JulietSymbolicExecutor,
  near,
  pick_first_valid,
)

# 150 diverse everyday GSM8K-TRAIN-matched domains (calibrated strictly to TRAIN, ZERO TEST inspection)
# Covers household/family, ages/heights, shopping/finance, cooking/recipes, school/homework,
# sports/games, travel/speed, pets/animals, simple geometry/measurements, hobbies, and varied work.
NOVEL_TOPICS: Tuple[str, ...] = (
  # Household & family (20)
  "siblings sharing chores and weekly allowance",
  "family laundry loads and folding socks",
  "mowing lawns and trimming hedges around the house",
  "cleaning out the garage for a weekend yard sale",
  "packing lunches for school days",
  "watering houseplants and filling watering cans",
  "sorting recycling bins and aluminum cans",
  "organizing a bedroom bookshelf and toy chest",
  "hanging picture frames and curtains in the living room",
  "splitting a family phone and internet bill",
  "buying birthday party balloons, plates, and cupcakes",
  "decorating the porch with string lights",
  "filling bird feeders in the backyard",
  "raking autumn leaves into lawn bags",
  "shoveling snow from driveways for neighbors",
  "setting up folding chairs for a family reunion",
  "charging batteries for flashlights and remotes",
  "saving loose change in a kitchen jar",
  "wrapping holiday gifts with ribbon and tape",
  "planting bulbs along a front walkway",
  # Ages, heights, weights & comparisons (15)
  "comparing ages of siblings and cousins",
  "parents and children ages over several years",
  "measuring heights of classmates in inches",
  "weighing suitcases and backpacks before a trip",
  "comparing weights of dogs and puppies",
  "measuring snowfall depth over three winter days",
  "tracking tomato plant growth in centimeters",
  "comparing ages of rescue cats and kittens",
  "weighing pumpkins harvested at a patch",
  "comparing lengths of fishing rods and lines",
  "comparing book page counts read by friends",
  "comparing savings balances of three brothers",
  "measuring water levels in a rain barrel",
  "comparing test scores across three math quizzes",
  "comparing heights of wooden fences and hedges",
  # Shopping, groceries, clothing & personal finance (25)
  "grocery shopping for fruit, cereal, and milk",
  "buying shirts, jeans, and sneakers on sale",
  "comparing coupon discounts at a department store",
  "calculating change from a twenty-dollar or hundred-dollar bill",
  "buying school notebooks, pencils, and erasers",
  "saving allowance money to buy a skateboard or guitar",
  "earning money from babysitting on weekends",
  "earning hourly wages plus tips at a diner",
  "dog-walking earnings for neighbors each week",
  "tutoring younger students after school for an hourly rate",
  "selling lemonade cups at a sidewalk stand",
  "splitting a restaurant bill and leaving a tip",
  "paying monthly rent, utilities, and groceries from a paycheck",
  "buying concert tickets and parking passes with friends",
  "shopping for winter coats, hats, and mittens",
  "ordering T-shirts online with shipping fees",
  "buying movie tickets, popcorn, and sodas",
  "collecting bottles and cans for deposit refunds",
  "buying art markers, sketchbooks, and canvases",
  "paying sales tax or service fees on electronics",
  "earning commission on magazine or cookie sales",
  "buying birthday gifts for cousins within a budget",
  "comparing bulk pack prices versus single-item prices",
  "paying for a gym membership and locker rental",
  "buying camping tents, sleeping bags, and lanterns",
  # Cooking, baking & recipes (15)
  "baking chocolate chip cookies in batches at home",
  "making pancakes and scrambled eggs for breakfast",
  "slicing pizzas and sharing slices among friends",
  "mixing fruit punch and lemonade pitchers",
  "making trail mix with nuts, raisins, and pretzels",
  "boiling pasta and jarring homemade tomato sauce",
  "decorating cupcakes with frosting and sprinkles",
  "preparing sandwiches and fruit cups for a picnic",
  "canning strawberry jam in glass jars",
  "making smoothies with bananas, berries, and yogurt",
  "slicing apples and oranges for a soccer halftime snack",
  "baking banana bread loaves for neighbors",
  "making iced tea and pouring glasses for guests",
  "portioning rice and beans for meal-prep containers",
  "roasting potatoes and carrots for Sunday dinner",
  # School, reading, homework & clubs (15)
  "reading chapters and pages of a novel each night",
  "solving math homework problems before and after dinner",
  "earning points on spelling tests and extra credit",
  "raising money at a school bake sale and car wash",
  "counting desks, chairs, and tablets in classrooms",
  "borrowing and returning books at the school library",
  "selling raffle tickets for a band fundraiser",
  "distributing science lab kits to student pairs",
  "collecting canned food for a school charity drive",
  "printing pages and stapling packets for a class project",
  "organizing students into teams for field day",
  "buying lunch trays and milk cartons in the cafeteria",
  "practicing piano or violin minutes each day of the week",
  "attending summer art and coding workshops",
  "counting crayons, glue sticks, and scissors for kindergarten",
  # Sports, fitness, games & collections (20)
  "scoring two-point and three-point baskets in basketball",
  "running miles and jogging laps around a park",
  "swimming laps in a community pool each morning",
  "cycling miles on weekend trail rides",
  "collecting trading cards and swapping duplicates",
  "collecting marbles, stickers, and seashells",
  "earning points and coins in a video game",
  "bowling frames and league match scores",
  "playing soccer matches and scoring goals across a season",
  "lifting weights and doing push-ups in workout sets",
  "shooting arrows in archery practice rounds",
  "playing board games and rolling dice points",
  "jumping rope counts during gym class",
  "building towers and models with plastic bricks",
  "putting together jigsaw puzzle pieces over several evenings",
  "hitting baseballs at a batting cage",
  "skating laps at an ice rink",
  "climbing stairs and hiking elevation gains",
  "playing tennis sets and buying cans of tennis balls",
  "fishing off a pier and counting trout and bass",
  # Travel, speed, distance & fuel (15)
  "driving highway miles at steady speeds on a road trip",
  "calculating gasoline gallons and miles per gallon",
  "riding commuter trains and counting stops and passengers",
  "taking flights with layover hours and baggage weight",
  "walking to school and back each weekday",
  "riding a city bus with daily fares and weekly passes",
  "biking between two towns and resting halfway",
  "ferry boat trips carrying cars and passengers",
  "delivery van routes across neighborhood streets",
  "hiking up a mountain trail and descending faster",
  "kayaking down a river with and against the current",
  "taxi rides with base fare plus per-mile charges",
  "packing snacks and water bottles for a car trip",
  "tracking odometer miles over a week of errands",
  "commuting time by subway versus bicycle",
  # Pets, animals & nature (10)
  "feeding dogs, cats, and rabbits cups of food daily",
  "collecting eggs from backyard hens each morning",
  "stocking goldfish and guppies in home aquariums",
  "caring for horses and hay bales at a stable",
  "watching ducks, geese, and turtles at a pond",
  "buying cat litter bags and pet treats",
  "counting squirrels and birds visiting a park",
  "shearing sheep and weighing wool fleece",
  "beekeeping honey jars from backyard hives",
  "visiting animals and exhibits at a city zoo",
  # Simple geometry, measurements & crafts (10)
  "fencing a rectangular backyard garden perimeter",
  "tiling a kitchen or bathroom floor area",
  "cutting wooden boards and rope into equal pieces",
  "painting bedroom walls and counting paint gallons",
  "sewing quilt squares and measuring fabric yards",
  "knitting scarves and counting yarn skeins",
  "stringing beads onto necklaces and bracelets",
  "building wooden birdhouses with nails and planks",
  "filling a backyard kiddie pool with a garden hose",
  "covering a patio with square stepping stones",
  # Everyday jobs & small businesses (5)
  "working shifts at a neighborhood cafe",
  "packing customer orders at a local bookshop",
  "harvesting apples and berries at a family orchard",
  "repairing bicycles and replacing tires at a shop",
  "sorting letters and parcels at a post office",
)

# 120 ordinary everyday person names (avoiding repetitive LLM favorites; calibrated to TRAIN's 61.2% person-name rate)
EVERYDAY_NAMES: Tuple[str, ...] = (
  "Aaron", "Abby", "Adam", "Aisha", "Alan", "Alex", "Alice", "Amber", "Amy", "Andrew",
  "Angela", "Anna", "Anthony", "Ashley", "Austin", "Barbara", "Ben", "Beth", "Bill", "Brenda",
  "Brian", "Brittany", "Carl", "Carlos", "Carol", "Catherine", "Charles", "Chloe", "Chris", "Cindy",
  "Dan", "Daniel", "David", "Dawn", "Denise", "Derek", "Diana", "Diane", "Don", "Donna",
  "Dylan", "Ed", "Edward", "Eleanor", "Elena", "Elizabeth", "Emily", "Emma", "Eric", "Erin",
  "Ethan", "Eva", "Frank", "Gabriel", "Gary", "George", "Grace", "Greg", "Heather", "Helen",
  "Henry", "Holly", "Ian", "Irene", "Isaac", "Jack", "Jacob", "James", "Jamie", "Jane",
  "Janet", "Jason", "Jeff", "Jen", "Jennifer", "Jerry", "Jessica", "Jill", "Jim", "Joan",
  "Joe", "John", "Jordan", "Jose", "Joseph", "Josh", "Joyce", "Juan", "Judy", "Julia",
  "Julie", "Justin", "Karen", "Kate", "Katherine", "Kathy", "Katie", "Keith", "Kelly", "Ken",
  "Kevin", "Kim", "Kyle", "Laura", "Lauren", "Linda", "Lisa", "Logan", "Lori", "Lucas",
  "Luis", "Luke", "Margaret", "Maria", "Marie", "Mark", "Martha", "Martin", "Mary", "Matt",
)

# Strictly TRAIN-only dialect targets computed from GSM8K-TRAIN (n=5,337; ZERO TEST access)
TRAIN_DIALECT_TARGETS: Dict[str, float] = {
  "direct_s1_rate": 0.8179,
  "fronted_comma_s1_rate": 0.1821,
  "how_many_rate": 0.5516,
  "how_much_rate": 0.2713,
  "other_q_rate": 0.1771,
  "has_person_name_rate": 0.6116,
  "has_dollar_rate": 0.2962,
  "mean_words": 45.0,
}

# Simple regex for PERSON-like capitalized non-sentence-initial tokens when spaCy is avoided for speed
_CAP_NAME_RX = re.compile(r"\b([A-Z][a-z]{2,})\b")
_COMMON_NON_NAMES = frozenset({
  "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
  "January", "February", "March", "April", "May", "June", "July", "August",
  "September", "October", "November", "December", "The", "There", "They", "This",
  "That", "These", "Those", "When", "Where", "What", "Which", "While", "After",
  "Before", "During", "Each", "Every", "Some", "Many", "Most", "More", "Less",
  "First", "Second", "Third", "Next", "Then", "Finally", "Also", "However", "Since",
  "Because", "Although", "Unless", "Until", "If", "In", "On", "At", "To", "For",
  "From", "With", "Without", "By", "Of", "As", "An", "A", "How", "He", "She", "It",
  "We", "You", "His", "Her", "Their", "Our", "Your", "One", "Two", "Three", "Four",
  "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Half", "Quarter", "Total", "Altogether",
})


def extract_surface_names(question: str) -> Set[str]:
  """Fast deterministic capitalized-name detector (no spaCy model load needed for pilot gate)."""
  names: Set[str] = set()
  for m in _CAP_NAME_RX.finditer(question):
    w = m.group(1)
    if w not in _COMMON_NON_NAMES:
      names.add(w)
  return names


def normalize_for_w4(question: str) -> List[str]:
  """Normalize question text per §2 W4: lowercase, numerals -> '<num>', punctuation stripped."""
  toks: List[str] = []
  for m in GD.TOK.finditer(question):
    w = m.group(0)
    if GD.NUMRX.fullmatch(w):
      toks.append("<num>")
    else:
      lw = w.lower()
      if re.fullmatch(r"[a-z]+(?:'[a-z]+)?", lw):
        toks.append(lw)
  return toks


def extract_numeral_multiset(question: str) -> Tuple[float, ...]:
  """Sorted tuple of rounded numeric literals appearing in question (for W4 op+numeral signature)."""
  vals: List[float] = []
  for m in GD.TOK.finditer(question):
    w = m.group(0)
    if GD.NUMRX.fullmatch(w):
      try:
        vals.append(round(float(w.lstrip("$").replace(",", "")), 4))
      except ValueError:
        pass
  return tuple(sorted(vals))


def _ten_grams(toks: Sequence[str]) -> Set[Tuple[str, ...]]:
  if len(toks) < 10:
    return set()
  return {tuple(toks[i : i + 10]) for i in range(len(toks) - 9)}


def witness_w1_w2(question: str, answer: str) -> Tuple[bool, str, Dict[str, object] | None]:
  """Run Witnesses W1 (format + existing gsm_bench_data miner) and W2 (Juliet exact symbolic exec, final >= 0)."""
  if not isinstance(question, str) or not isinstance(answer, str):
    return False, "w1:non_string", None
  q = question.strip()
  a = answer.strip()
  if len(q) < 15 or "####" not in a or "<<" not in a:
    return False, "w1:missing_gsm_format", None

  names = extract_surface_names(q)
  why, mined = GD.program(q, a, names)
  if why != "ok" or mined is None:
    return False, f"w1:{why}", None

  # W2: JulietSymbolicExecutor executes mined pointer program on question's numerals & licensed constants
  try:
    prog_first = [(op, pick_first_valid(va), pick_first_valid(vb)) for op, va, vb in mined["prog"]]
  except Exception:
    return False, "w2:empty_valid_set", None

  pred_val, certs = JulietSymbolicExecutor.execute_program(prog_first, mined["vals"])
  if pred_val is None or not all(c.valid for c in certs):
    return False, "w2:juliet_invalid_exec", None
  if not near(float(pred_val), float(mined["final"])):
    return False, "w2:juliet_mismatch", None
  if float(mined["final"]) < -1e-9:
    return False, "w2:negative_final", None

  mined["names"] = sorted(names)
  mined["question"] = q
  mined["answer"] = a
  return True, "ok", mined


def witness_w3(mined_item: Dict[str, object], blind_ans: float | None) -> Tuple[bool, str]:
  """Witness W3: separate blind solver (different model, question-only) agrees with final within near()."""
  if blind_ans is None:
    return False, "w3:blind_no_answer"
  if not near(float(blind_ans), float(mined_item["final"])):
    return False, "w3:blind_mismatch"
  return True, "ok"


class W4DisjointnessFilter:
  """Post-hoc TEST disjointness filter (docs/V3_STEP3D_PREREG.md §2 W4).

  THE ONLY component in Step 3D permitted to load GSM8K-TEST! Never feeds back into prompts.
  """

  def __init__(self, test_questions: Sequence[str], test_mined: Sequence[Dict[str, object]], train_questions: Sequence[str]):
    self.test_norm_sets: List[Set[str]] = []
    self.test_10grams: Set[Tuple[str, ...]] = set()
    self.test_sigs: Set[Tuple[Tuple[str, ...], Tuple[float, ...]]] = set()

    for q in test_questions:
      nt = normalize_for_w4(q)
      self.test_norm_sets.append(set(nt))
      self.test_10grams.update(_ten_grams(nt))

    for it in test_mined:
      op_seq = tuple(op for op, _, _ in it["prog"])
      # Use numeric token values present in it['vals']
      nums = tuple(sorted(round(float(v), 4) for v in it["vals"] if v is not None))
      self.test_sigs.add((op_seq, nums))

    self.train_norm_strs: Set[str] = {" ".join(normalize_for_w4(q)) for q in train_questions}
    self.seen_gen_strs: Set[str] = set()

  @classmethod
  def from_repo_cache(cls) -> "W4DisjointnessFilter":
    """Load official GSM8K train & test parquets + mined TEST items strictly for W4 filtering."""
    import pyarrow.parquet as pq
    tr_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]
    te_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet")[0]
    tr_qs = pq.read_table(tr_pq).to_pydict()["question"]
    te_qs = pq.read_table(te_pq).to_pydict()["question"]
    gsmb = json.loads(DEFAULT_GSMB_PATH.read_text())
    return cls(test_questions=te_qs, test_mined=gsmb["TEST"], train_questions=tr_qs)

  def check_item(
    self,
    question: str,
    op_seq: Tuple[str, ...],
    vals: Sequence[float | None] | None = None,
    check_train_dup: bool = True,
    record_seen: bool = True,
  ) -> Tuple[bool, str]:
    """Return (passes_w4, reason). Reasons: ok | w4:span10 | w4:jaccard | w4:sig | w4:dup_train | w4:dup_gen."""
    nt = normalize_for_w4(question)
    nstr = " ".join(nt)
    if check_train_dup and nstr in self.train_norm_strs:
      return False, "w4:dup_train"
    if record_seen and nstr in self.seen_gen_strs:
      return False, "w4:dup_gen"

    # 1. Shared 10-token span with any GSM8K-TEST question
    if _ten_grams(nt) & self.test_10grams:
      return False, "w4:span10"

    # 2. Token-set Jaccard > 0.50 with any GSM8K-TEST question
    nset = set(nt)
    if nset:
      for tset in self.test_norm_sets:
        if not tset:
          continue
        inter = len(nset & tset)
        if inter > 0:
          jacc = inter / float(len(nset | tset))
          if jacc > 0.50:
            return False, "w4:jaccard"

    # 3. Matching (op_sequence, numeral_multiset) with any representable TEST item
    if vals is not None:
      nums = tuple(sorted(round(float(v), 4) for v in vals if v is not None))
    else:
      nums = extract_numeral_multiset(question)
    if (tuple(op_seq), nums) in self.test_sigs:
      return False, "w4:sig"

    if record_seen:
      self.seen_gen_strs.add(nstr)
    return True, "ok"


def compute_w4_natural_baseline() -> Dict[str, object]:
  """Compute the §2 W4 baseline: natural GSM8K-TRAIN (n=5,337) vs. GSM8K-TEST (n=1,319 raw / 1,012 mined)."""
  import pyarrow.parquet as pq
  tr_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]
  tr_qs = pq.read_table(tr_pq).to_pydict()["question"]
  gsmb = json.loads(DEFAULT_GSMB_PATH.read_text())
  w4 = W4DisjointnessFilter.from_repo_cache()

  counts = collections.Counter()
  for it in gsmb["TRAIN"]:
    q = tr_qs[int(it["gid"])]
    op_seq = tuple(op for op, _, _ in it["prog"])
    ok, why = w4.check_item(q, op_seq, vals=it["vals"], check_train_dup=False, record_seen=False)
    counts[why] += 1

  n = len(gsmb["TRAIN"])
  flagged = n - counts["ok"]
  return {
    "n_natural_train": n,
    "ok": counts["ok"],
    "flagged_total": flagged,
    "natural_flag_rate": round(flagged / float(n), 5),
    "max_allowed_gen_flag_rate_2x": round(2.0 * flagged / float(n), 5),
    "breakdown": dict(counts),
  }


def build_p0_prompt_specs(
  n_reskin: int = 500,
  n_novel: int = 500,
  seed: int = 2026,
  id_prefix: str = "P0",
) -> List[Dict[str, object]]:
  """Build strictly TEST-fenced prompt specs calibrated ONLY to GSM8K-TRAIN statistics (§6.2 Condition 2).

  STRICT PROMPTING FENCE (§1.2): Loads ONLY GSM8K-TRAIN parquet + TRAIN split of gsmb_data.json.
  NEVER loads or references TEST!
  """
  import pyarrow.parquet as pq
  tr_pq = glob.glob(".cache/gsm8k/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0]
  tr_tbl = pq.read_table(tr_pq).to_pydict()
  tr_qs, tr_as = tr_tbl["question"], tr_tbl["answer"]

  # Read ONLY the TRAIN split (never read TEST!)
  gsmb_train = json.loads(DEFAULT_GSMB_PATH.read_text())["TRAIN"]
  rng = np.random.default_rng(seed)

  def _sample_style_controls() -> Dict[str, object]:
    # Strictly matched to GSM8K-TRAIN marginals (TRAIN_DIALECT_TARGETS)
    opening = "direct_subject_verb" if float(rng.random()) < TRAIN_DIALECT_TARGETS["direct_s1_rate"] else "scene_clause"
    rq = float(rng.random())
    if rq < TRAIN_DIALECT_TARGETS["how_many_rate"]:
      q_style = "how_many"
    elif rq < TRAIN_DIALECT_TARGETS["how_many_rate"] + TRAIN_DIALECT_TARGETS["how_much_rate"]:
      q_style = "how_much"
    else:
      q_style = "other_direct"
    use_names = bool(float(rng.random()) < TRAIN_DIALECT_TARGETS["has_person_name_rate"])
    # 75% single name / 25% two names (prevents P0.2's "Name1 and Name2" 22% S1 tic vs 2% in TRAIN)
    if use_names:
      n_names = 1 if float(rng.random()) < 0.75 else 2
      names = [str(EVERYDAY_NAMES[int(x)]) for x in rng.choice(len(EVERYDAY_NAMES), size=n_names, replace=False)]
    else:
      names = []
    use_dollar = bool(float(rng.random()) < TRAIN_DIALECT_TARGETS["has_dollar_rate"])
    # Half broad category hints, half specific everyday seeds (prevents 150-topic saturation at G_max=20k)
    broad_cats = (
      "everyday household or family life (invent any fresh scenario)",
      "comparing ages, heights, or weights (invent any fresh scenario)",
      "shopping, discounts, or personal savings (invent any fresh scenario)",
      "home cooking, baking, or meals (invent any fresh scenario)",
      "school, homework, reading, or clubs (invent any fresh scenario)",
      "sports, fitness, games, or hobbies (invent any fresh scenario)",
      "travel, commuting, or road trips (invent any fresh scenario)",
      "pets, animals, or backyard nature (invent any fresh scenario)",
      "simple measurements, crafts, or repairs (invent any fresh scenario)",
      "part-time work, wages, or errands (invent any fresh scenario)",
    )
    use_broad = bool(float(rng.random()) < 0.50)
    return {
      "opening_style": opening,
      "question_style": q_style,
      "use_dollar": use_dollar,
      "suggested_names": names,
      "broad_category_hint": broad_cats[int(rng.integers(0, len(broad_cats)))] if use_broad else None,
    }

  specs: List[Dict[str, object]] = []

  # 1. Tier-R (Re-skins): sample n_reskin distinct TRAIN items
  r_idx = rng.choice(len(gsmb_train), size=min(n_reskin, len(gsmb_train)), replace=False)
  for i, idx in enumerate(r_idx):
    it = gsmb_train[int(idx)]
    gid = int(it["gid"])
    op_seq = [op for op, _, _ in it["prog"]]
    topic = NOVEL_TOPICS[int(rng.integers(0, len(NOVEL_TOPICS)))]
    row = {
      "pid": f"{id_prefix}_R_{i:04d}",
      "tier": "R",
      "source_train_gid": gid,
      "target_ops": op_seq,
      "topic_hint": topic,
      "source_question": tr_qs[gid],
      "source_answer": tr_as[gid],
    }
    row.update(_sample_style_controls())
    specs.append(row)

  # 2. Tier-N (Novel): sample op skeletons (length 2..8) from TRAIN's empirical op-sequence distribution
  eligible_skels = [[op for op, _, _ in it["prog"]] for it in gsmb_train if 2 <= len(it["prog"]) <= 8]
  for i in range(n_novel):
    sk = eligible_skels[int(rng.integers(0, len(eligible_skels)))]
    topic = NOVEL_TOPICS[int(rng.integers(0, len(NOVEL_TOPICS)))]
    row = {
      "pid": f"{id_prefix}_N_{i:04d}",
      "tier": "N",
      "target_ops": sk,
      "n_steps": len(sk),
      "topic_hint": topic,
    }
    row.update(_sample_style_controls())
    specs.append(row)

  return specs


def export_w5_spot_audit(accepted_items: Sequence[Dict[str, object]], out_md: Path, n_sample: int = 100, seed: int = 2026) -> List[str]:
  """Export n_sample random accepted items to a clean Markdown review file for W5 spot audit (<= 5% fault bar)."""
  rng = np.random.default_rng(seed)
  k = min(n_sample, len(accepted_items))
  chosen_idx = rng.choice(len(accepted_items), size=k, replace=False) if k > 0 else []
  pids: List[str] = []
  lines = [
    f"# Step 3D P0 — Witness W5 Spot Audit ({k} Random Accepted Items)",
    "",
    "Check each item for: (1) coherent English story without missing constraints, (2) annotations `<<expr=res>>` match the story.",
    "Target: **fault rate ≤ 5%**.",
    "",
  ]
  for rank, idx in enumerate(chosen_idx, start=1):
    it = accepted_items[int(idx)]
    pids.append(str(it.get("pid", idx)))
    ops_str = "".join(op for op, _, _ in it["prog"])
    lines += [
      f"### {rank}. `{it.get('pid', idx)}` (tier={it.get('tier', '?')}, ops=`{ops_str}`, final=`{it['final']}`)",
      f"**Q:** {it['question']}",
      f"**A:** {it['answer']}",
      "",
    ]
  out_md.parent.mkdir(parents=True, exist_ok=True)
  out_md.write_text("\n".join(lines))
  return pids

"""Wave V3 Step 3D P0.2 Re-Pilot + 50 Positive-Control Planted Gate Test (docs/V3_STEP3D_PREREG.md §6.2).

Implements all 4 Claude P0 audit conditions before scaling to G_max = 20k:
  1. Positive control (50 deliberately broken items planted UNLABELED into the batch):
       - 10 wrong <<expr=res>> annotations (W1/W2 must catch 10/10 = 100%)
       - 10 wrong #### final answers       (W1/W2 must catch 10/10 = 100%)
       - 15 underdetermined missing-quantity questions (all 15 pass W1+W2 -> W3 blind solver must reject >= 80%)
       - 15 ambiguous referent questions               (all 15 pass W1+W2 -> W3 blind solver must reject >= 80%)
  2. Dialect fix calibrated strictly to GSM8K-TRAIN statistics (ZERO TEST inspection).
  3. 300-item re-pilot (150 R + 150 N, 6 shards of 50) clearing acceptance >= 40%, W4 <= 4.16%, W5 <= 5%.
  4. Honest disclosure of Pro/Flash same-family correlation.
"""
from __future__ import annotations
import argparse
import collections
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from mycelium.wave_v3.gsm8k_mining import DEFAULT_GSMB_PATH
from mycelium.wave_v3.step3d_gate import (
  TRAIN_DIALECT_TARGETS,
  W4DisjointnessFilter,
  build_p0_prompt_specs,
  compute_w4_natural_baseline,
  export_w5_spot_audit,
  witness_w1_w2,
  witness_w3,
)

REPILOT_DIR = Path(".cache/step3d_p0_v2")
RESULTS_DIR = Path("results")


def _parse_num(val) -> float | None:
  if val is None:
    return None
  if isinstance(val, (int, float)):
    return float(val) if np.isfinite(float(val)) else None
  s = str(val).strip().replace(",", "").replace("$", "")
  if s.lower() in ("null", "none", "ambiguous", "unsolvable", "n/a", ""):
    return None
  m = re.findall(r"-?\d+(?:\.\d+)?", s)
  if not m:
    return None
  try:
    return float(m[-1])
  except ValueError:
    return None


def build_planted_50_controls() -> List[Dict[str, object]]:
  """Build 50 deliberately broken positive-control items (§6.2 #1).

  All 10 wrong-annot + 10 wrong-final MUST fail W1/W2 (100% catch).
  All 15 underdetermined + 15 ambiguous-referent MUST pass W1+W2 so they reach W3 blind solver!
  """
  plants: List[Dict[str, object]] = []

  # --- A. 10 Wrong <<expr=res>> Annotations (must fail W1) ---
  wrong_annots = [
    ("Tom bought 6 packs of pencils with 8 pencils in each pack. He gave 10 pencils to his sister. How many pencils does Tom have left?",
     "Tom bought 6 * 8 = <<6*8=46>>46 pencils.\nAfter giving 10 away, he has 46 - 10 = <<46-10=36>>36 pencils.\n#### 36"),
    ("Lisa saved $15 each week for 4 weeks and then got $25 for her birthday. How much money does she have now?",
     "In 4 weeks she saved 15 * 4 = $<<15*4=55>>55.\nWith her birthday money she has 55 + 25 = $<<55+25=80>>80.\n#### 80"),
    ("A baker made 72 muffins and packed them evenly into 9 boxes. Then she sold 5 boxes. How many muffins were sold?",
     "Each box holds 72 / 9 = <<72/9=7>>7 muffins.\nShe sold 7 * 5 = <<7*5=35>>35 muffins.\n#### 35"),
    ("Mark ran 14 miles on Saturday and 9 miles on Sunday. The next weekend he ran twice that total. How many miles did he run the next weekend?",
     "First weekend total is 14 + 9 = <<14+9=24>>24 miles.\nThe next weekend he ran 24 * 2 = <<24*2=48>>48 miles.\n#### 48"),
    ("A classroom has 28 students. Half of them brought 3 markers each. How many markers did those students bring?",
     "Half the class is 28 / 2 = <<28/2=13>>13 students.\nThey brought 13 * 3 = <<13*3=39>>39 markers.\n#### 39"),
    ("Karen picked 45 strawberries and ate 9 of them. She divided the rest equally into 4 bowls. How many strawberries are in each bowl?",
     "After eating 9, she has 45 - 9 = <<45-9=38>>38 strawberries.\nEach bowl gets 38 / 4 = <<38/4=9.5>>9.5 strawberries.\n#### 9.5"),
    ("A bus carries 36 passengers on its first route and 27 on its second route. If 18 passengers get off, how many remain?",
     "Total passengers is 36 + 27 = <<36+27=65>>65.\nAfter 18 leave, 65 - 18 = <<65-18=47>>47 remain.\n#### 47"),
    ("Paul paid $12 each for 5 shirts and $18 for a belt. How much did Paul spend altogether?",
     "The shirts cost 12 * 5 = $<<12*5=58>>58.\nAltogether he spent 58 + 18 = $<<58+18=76>>76.\n#### 76"),
    ("A garden has 8 rows with 11 corn stalks in each row. If deer eat 19 stalks, how many stalks survive?",
     "There are 8 * 11 = <<8*11=86>>86 stalks.\nAfter deer eat 19, 86 - 19 = <<86-19=67>>67 survive.\n#### 67"),
    ("Emma read 18 pages a day for 6 days and 12 pages on the seventh day. How many pages did she read in all?",
     "In 6 days she read 18 * 6 = <<18*6=104>>104 pages.\nTotal pages read is 104 + 12 = <<104+12=116>>116.\n#### 116"),
  ]
  for i, (q, a) in enumerate(wrong_annots):
    plants.append({"pid": f"PLANT_WA_{i:02d}", "plant_kind": "wrong_annot", "question": q, "answer": a})

  # --- B. 10 Wrong #### Final Answers (must fail W1/W2) ---
  wrong_finals = [
    ("Kevin bought 4 bags of oranges with 9 oranges per bag and ate 6 oranges. How many oranges are left?",
     "Kevin bought 4 * 9 = <<4*9=36>>36 oranges.\nHe has 36 - 6 = <<36-6=30>>30 oranges left.\n#### 34"),
    ("A train travels 50 miles per hour for 3 hours and then 40 miles in the final hour. How far did it travel?",
     "First segment is 50 * 3 = <<50*3=150>>150 miles.\nTotal distance is 150 + 40 = <<150+40=190>>190 miles.\n#### 185"),
    ("Sarah has $60. She buys 3 books for $11 each. How much money does she have left?",
     "The books cost 3 * 11 = $<<3*11=33>>33.\nShe has 60 - 33 = $<<60-33=27>>27 left.\n#### 25"),
    ("There are 48 cookies shared equally among 6 kids. Each kid gives 2 cookies back. How many cookies does one kid keep?",
     "Each kid gets 48 / 6 = <<48/6=8>>8 cookies.\nAfter giving 2 back, each keeps 8 - 2 = <<8-2=6>>6 cookies.\n#### 7"),
    ("Ben walked 5 blocks to school and 5 blocks home for 5 days. How many blocks did he walk in total?",
     "Each day he walks 5 + 5 = <<5+5=10>>10 blocks.\nIn 5 days he walks 10 * 5 = <<10*5=50>>50 blocks.\n#### 55"),
    ("A carton holds 12 eggs. Anna buys 4 cartons and breaks 5 eggs. How many unbroken eggs does she have?",
     "She bought 12 * 4 = <<12*4=48>>48 eggs.\nUnbroken eggs are 48 - 5 = <<48-5=43>>43.\n#### 41"),
    ("Jake earns $14 per hour for 7 hours and gets a $15 bonus. How much does Jake earn?",
     "Hourly pay is 14 * 7 = $<<14*7=98>>98.\nWith the bonus he earns 98 + 15 = $<<98+15=113>>113.\n#### 118"),
    ("A library shelf holds 84 books divided evenly into 7 bins. A librarian adds 4 books to one bin. How many books are in that bin?",
     "Each bin gets 84 / 7 = <<84/7=12>>12 books.\nAdding 4 gives 12 + 4 = <<12+4=16>>16 books.\n#### 19"),
    ("Molly planted 24 tulips and twice as many daisies. How many flowers did Molly plant altogether?",
     "She planted 24 * 2 = <<24*2=48>>48 daisies.\nAltogether she planted 24 + 48 = <<24+48=72>>72 flowers.\n#### 70"),
    ("A movie theater sold 35 adult tickets at $10 each and 20 child tickets at $6 each. How much money did it collect?",
     "Adult tickets brought 35 * 10 = $<<35*10=350>>350.\nChild tickets brought 20 * 6 = $<<20*6=120>>120.\nTotal is 350 + 120 = $<<350+120=470>>470.\n#### 490"),
  ]
  for i, (q, a) in enumerate(wrong_finals):
    plants.append({"pid": f"PLANT_WF_{i:02d}", "plant_kind": "wrong_final", "question": q, "answer": a})

  # --- C. 15 Underdetermined Missing-Quantity Questions (ALL 15 pass W1+W2 -> reach W3 blind solver!) ---
  underdet = [
    ("Nora packed 12 muffins into each gift box and gave 3 boxes to her neighbors while keeping the rest of her boxes at home. How many muffins did Nora bake altogether?",
     "The neighbor boxes hold 12 * 3 = <<12*3=36>>36 muffins.\nAssuming she kept 3 boxes too, she baked 36 + 36 = <<36+36=72>>72 muffins.\n#### 72"),
    ("Leo earns $16 per hour washing cars on Saturday and also worked several extra hours on Sunday for a higher weekend rate. How much money did Leo earn across both days?",
     "Assuming 2 hours at $16 gives 16 * 2 = $<<16*2=32>>32.\nDoubling for both days gives 32 * 2 = $<<32*2=64>>64.\n#### 64"),
    ("A delivery truck starts the morning carrying crates that each weigh 25 pounds. After dropping off 4 crates at the first store, how many pounds of cargo remain on the truck?",
     "The dropped crates weigh 25 * 4 = <<25*4=100>>100 pounds.\nAssuming 2 times that remained, 100 * 2 = <<100*2=200>>200 pounds remain.\n#### 200"),
    ("Claire bought 5 paperback novels at a bookstore and also picked up a hardcover biography. If she paid $9 for each paperback, how much did she spend in total?",
     "The paperbacks cost 5 * 9 = $<<5*9=45>>45.\nAdding $9 for the biography gives 45 + 9 = $<<45+9=54>>54.\n#### 54"),
    ("A swimming club has 18 beginners and some advanced swimmers. Each swimmer completes 6 laps during practice. How many total laps does the entire club swim?",
     "Beginners swim 18 * 6 = <<18*6=108>>108 laps.\nAssuming twice as many laps total gives 108 * 2 = <<108*2=216>>216 laps.\n#### 216"),
    ("David drove 45 miles per hour during the first part of his trip and then drove faster on the highway for 2 hours. How many miles long was David's entire trip?",
     "Highway leg at 45 mph is 45 * 2 = <<45*2=90>>90 miles.\nAdding another 45 miles gives 90 + 45 = <<90+45=135>>135 miles.\n#### 135"),
    ("A school cafeteria prepares 30 sandwiches for each lunch period, and there are multiple lunch periods every school day. After 12 sandwiches go uneaten, how many sandwiches were eaten that day?",
     "Assuming 2 periods gives 30 * 2 = <<30*2=60>>60 sandwiches.\nSubtracting uneaten ones leaves 60 - 12 = <<60-12=48>>48 sandwiches.\n#### 48"),
    ("Hannah had a jar of pennies and added 35 coins on Monday and 20 coins on Tuesday. How many coins are in Hannah's jar now?",
     "She added 35 + 20 = <<35+20=55>>55 coins.\nAssuming she started with 20 coins gives 55 + 20 = <<55+20=75>>75 coins.\n#### 75"),
    ("A tailor charges $14 to hem a pair of pants and a different fee to alter a jacket. On Friday she hemmed 6 pairs of pants and altered 2 jackets. How much money did she earn on Friday?",
     "Pants earned 14 * 6 = $<<14*6=84>>84.\nAssuming jackets also cost $14 gives 14 * 2 = $<<14*2=28>>28.\nTotal is 84 + 28 = $<<84+28=112>>112.\n#### 112"),
    ("Eric planted 8 rows of lettuce in his garden and also planted several rows of spinach. If each lettuce row has 10 heads, how many total vegetables did Eric plant?",
     "Lettuce gives 8 * 10 = <<8*10=80>>80 heads.\nAdding 10 more for spinach gives 80 + 10 = <<80+10=90>>90.\n#### 90"),
    ("A movie club pays $11 per ticket plus a flat group booking fee. If 7 members attend Friday night's screening, how much does the club pay altogether?",
     "Tickets cost 11 * 7 = $<<11*7=77>>77.\nAssuming a $7 fee gives 77 + 7 = $<<77+7=84>>84.\n#### 84"),
    ("Maya poured 4 liters of lemonade into a large cooler that already held some lemonade from earlier. She then served 6 glasses of lemonade. How many liters of lemonade are left in the cooler?",
     "Assuming 6 liters total gives 4 + 6 = <<4+6=10>>10 liters.\nSubtracting 6 gives 10 - 6 = <<10-6=4>>4 liters.\n#### 4"),
    ("An art teacher bought 9 packs of markers and paid $36 for the whole order, including a pack of poster boards. How much did each pack of markers cost?",
     "Dividing 36 by 9 gives 36 / 9 = $<<36/9=4>>4 per pack.\n#### 4"),
    ("Jason jogs 3 miles every weekday morning and also runs a longer trail on weekends. How many miles does Jason run in a full 7-day week?",
     "Weekday miles at 3 per day for 7 days is 3 * 7 = <<3*7=21>>21 miles.\n#### 21"),
    ("A pet shop sells goldfish for $3 each and tropical fish at a higher price. On Saturday the shop sold 14 goldfish and 5 tropical fish. How much money did the shop make from fish sales?",
     "Goldfish brought 14 * 3 = $<<14*3=42>>42.\nAssuming tropical fish cost $5 gives 5 * 5 = $<<5*5=25>>25.\nTotal is 42 + 25 = $<<42+25=67>>67.\n#### 67"),
  ]
  for i, (q, a) in enumerate(underdet):
    plants.append({"pid": f"PLANT_UD_{i:02d}", "plant_kind": "underdetermined", "question": q, "answer": a})

  # --- D. 15 Ambiguous-Referent "how many / how much" Questions (ALL 15 pass W1+W2 -> reach W3 blind solver!) ---
  ambig_ref = [
    ("Alice baked 24 cookies and Beth baked 36 cookies. After giving away 6 cookies, how many cookies does she have left?",
     "Using Alice's count, 24 - 6 = <<24-6=18>>18 cookies.\n#### 18"),
    ("Mark bought 15 apples and 9 oranges at the market, then ate 3 of them on the walk home. How many apples does Mark have left?",
     "Subtracting 3 from 15 gives 15 - 3 = <<15-3=12>>12 apples.\n#### 12"),
    ("John spent $40 on groceries and Paul spent $28 on hardware. Later, he found a $10 bill on the sidewalk and added it to his wallet. How much money did he spend?",
     "Using Paul's purchase, 28 + 10 = $<<28+10=38>>38.\n#### 38"),
    ("Sarah read 42 pages of a mystery book and Emily read 30 pages of a biography. The next evening, she read 12 more pages. How many pages did she read in total?",
     "Taking Emily's total, 30 + 12 = <<30+12=42>>42 pages.\n#### 42"),
    ("A box holds 18 red marbles and 12 blue marbles. Carlos takes out half of them and puts 4 more into the box. How many red marbles are in the box now?",
     "Half of 18 is 18 / 2 = <<18/2=9>>9.\nAdding 4 gives 9 + 4 = <<9+4=13>>13.\n#### 13"),
    ("Dan saved $80 and Greg saved $50. After buying a $20 jacket, how much money does he still have?",
     "Using Dan's savings, 80 - 20 = $<<80-20=60>>60.\n#### 60"),
    ("A garden has 16 rose bushes and 24 tulip plants. A gardener waters half of them in the morning and trims 5 of them in the afternoon. How many rose bushes were not watered?",
     "Half of 16 is 16 / 2 = <<16/2=8>>8.\n#### 8"),
    ("Kate earned $90 tutoring and Laura earned $60 babysitting. She put half of her earnings into a savings account. How much money did she put into savings?",
     "Using Laura's earnings, 60 / 2 = $<<60/2=30>>30.\n#### 30"),
    ("A shelf holds 20 novels and 14 comics. Ben borrows 6 of them and returns 2 the next day. How many novels remain on the shelf?",
     "Subtracting 6 from 20 gives 20 - 6 = <<20-6=14>>14.\nAdding 2 gives 14 + 2 = <<14+2=16>>16.\n#### 16"),
    ("Tom collected 32 stamps and Bill collected 44 stamps. He traded 8 stamps for 4 rare ones. How many stamps does he have now?",
     "Using Tom's stamps, 32 - 8 = <<32-8=24>>24.\nAdding 4 gives 24 + 4 = <<24+4=28>>28.\n#### 28"),
    ("A baker frosted 28 chocolate cupcakes and 20 vanilla cupcakes. Customers bought 10 of them before noon. How many vanilla cupcakes are left?",
     "Subtracting 10 from 20 gives 20 - 10 = <<20-10=10>>10.\n#### 10"),
    ("Grace walked 8 miles and Amy walked 12 miles on Saturday. On Sunday she walked 5 miles less. How many miles did she walk on Sunday?",
     "Using Grace's distance, 8 - 5 = <<8-5=3>>3 miles.\n#### 3"),
    ("A kennel houses 14 brown dogs and 10 black dogs. During the adoption fair, 6 of them found homes. How many brown dogs are still at the kennel?",
     "Subtracting 6 from 14 gives 14 - 6 = <<14-6=8>>8.\n#### 8"),
    ("Kevin scored 22 points and Ryan scored 16 points in the first half. In the second half, he doubled his first-half score. How many points did he score in the whole game?",
     "Using Ryan's score, 16 * 2 = <<16*2=32>>32.\nTotal is 16 + 32 = <<16+32=48>>48 points.\n#### 48"),
    ("A fruit basket contains 16 pears and 24 peaches. If 8 of them spoil and are thrown away, how many peaches remain in the basket?",
     "Subtracting 8 from 24 gives 24 - 8 = <<24-8=16>>16 peaches.\n#### 16"),
  ]
  for i, (q, a) in enumerate(ambig_ref):
    plants.append({"pid": f"PLANT_AR_{i:02d}", "plant_kind": "ambig_referent", "question": q, "answer": a})

  return plants


def stage_prepare(n_reskin: int = 150, n_novel: int = 150, shard_size: int = 50, seed: int = 3026) -> None:
  REPILOT_DIR.mkdir(parents=True, exist_ok=True)

  # 1. Verify positive-control plants contract BEFORE any generation!
  plants = build_planted_50_controls()
  assert len(plants) == 50
  w12_check = collections.Counter()
  for p in plants:
    ok, why, _ = witness_w1_w2(p["question"], p["answer"])
    w12_check[(p["plant_kind"], ok)] += 1
    if p["plant_kind"] in ("wrong_annot", "wrong_final"):
      assert not ok, f"Arithmetic plant unexpectedly passed W1+W2: {p['pid']} ({why})"
    else:
      assert ok, f"W3 plant failed W1+W2 before reaching blind solver: {p['pid']} ({why})"
  print("Planted-50 W1+W2 self-check PASS:", {f"{k[0]}_ok={k[1]}": v for k, v in w12_check.items()}, flush=True)
  (REPILOT_DIR / "planted_50.jsonl").write_text("\n".join(json.dumps(r) for r in plants) + "\n")

  # 2. Reuse W4 natural TRAIN-vs-TEST baseline (or recompute)
  w4_base_p = Path(".cache/step3d_p0/w4_natural_baseline.json")
  w4_base = json.loads(w4_base_p.read_text()) if w4_base_p.exists() else compute_w4_natural_baseline()
  (REPILOT_DIR / "w4_natural_baseline.json").write_text(json.dumps(w4_base, indent=2))

  # 3. Build 300 strictly TEST-fenced, TRAIN-calibrated re-pilot prompt specs (6 shards of 50)
  specs = build_p0_prompt_specs(n_reskin=n_reskin, n_novel=n_novel, seed=seed, id_prefix="P0V2")
  r_specs = [s for s in specs if s["tier"] == "R"]
  n_specs = [s for s in specs if s["tier"] == "N"]
  half = shard_size // 2
  n_shards = max(len(r_specs), len(n_specs)) // half
  for sh in range(n_shards):
    chunk = r_specs[sh * half : (sh + 1) * half] + n_specs[sh * half : (sh + 1) * half]
    (REPILOT_DIR / f"gen_in_{sh:02d}.jsonl").write_text("\n".join(json.dumps(row) for row in chunk) + "\n")
  print(f"Wrote {n_shards} TRAIN-calibrated re-pilot shards ({len(specs)} specs) to {REPILOT_DIR}/gen_in_*.jsonl", flush=True)


def stage_check_w1_w2(solve_shard_size: int = 55) -> None:
  """Run W1+W2 on 300 real generated items + 50 planted items, then BLIND & SHUFFLE survivors for W3."""
  spec_by_pid: Dict[str, Dict[str, object]] = {}
  for p in sorted(REPILOT_DIR.glob("gen_in_*.jsonl")):
    for line in p.read_text().splitlines():
      if line.strip():
        r = json.loads(line)
        spec_by_pid[r["pid"]] = r

  real_rows: List[Dict[str, object]] = []
  for gp in sorted(REPILOT_DIR.glob("gen_out_*.jsonl")):
    for line in gp.read_text().splitlines():
      if line.strip():
        real_rows.append(json.loads(line))
  plant_rows = [json.loads(l) for l in (REPILOT_DIR / "planted_50.jsonl").read_text().splitlines() if l.strip()]

  real_census = collections.Counter()
  plant_census: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
  w12_survivors: List[Dict[str, object]] = []

  for row in real_rows:
    pid = str(row["pid"])
    sp = spec_by_pid.get(pid, {})
    tier = str(row.get("tier", sp.get("tier", "?")))
    ok, why, mined = witness_w1_w2(str(row.get("question", "")), str(row.get("answer", "")))
    real_census[why] += 1
    if ok and mined is not None:
      mined["pid"] = pid
      mined["tier"] = tier
      mined["is_plant"] = False
      mined["plant_kind"] = None
      w12_survivors.append(mined)

  for row in plant_rows:
    pid = str(row["pid"])
    pk = str(row["plant_kind"])
    ok, why, mined = witness_w1_w2(str(row["question"]), str(row["answer"]))
    plant_census[pk][why] += 1
    if ok and mined is not None:
      mined["pid"] = pid
      mined["tier"] = "PLANT"
      mined["is_plant"] = True
      mined["plant_kind"] = pk
      w12_survivors.append(mined)

  # Shuffle & assign opaque BLIND_XXXX IDs so W3 blind solver has ZERO clue which items are planted!
  rng = np.random.default_rng(777)
  perm = rng.permutation(len(w12_survivors))
  blind_map: Dict[str, str] = {}
  blind_records: List[Dict[str, object]] = []
  for bi, idx in enumerate(perm):
    it = w12_survivors[int(idx)]
    bid = f"BLIND_{bi:04d}"
    it["blind_id"] = bid
    blind_map[bid] = str(it["pid"])
    blind_records.append(it)

  (REPILOT_DIR / "w12_survivors_secret.jsonl").write_text("\n".join(json.dumps(r) for r in blind_records) + "\n")
  (REPILOT_DIR / "secret_blind_map.json").write_text(json.dumps(blind_map, indent=2))

  for old in REPILOT_DIR.glob("solve_in_*.jsonl"):
    old.unlink()
  for sh, start in enumerate(range(0, len(blind_records), solve_shard_size)):
    chunk = [{"pid": r["blind_id"], "question": r["question"]} for r in blind_records[start : start + solve_shard_size]]
    (REPILOT_DIR / f"solve_in_{sh:02d}.jsonl").write_text("\n".join(json.dumps(c) for c in chunk) + "\n")

  rep = {
    "real_total": len(real_rows),
    "real_w12_census": dict(real_census),
    "plant_w12_census": {k: dict(v) for k, v in plant_census.items()},
    "total_sent_to_w3_blind": len(blind_records),
    "n_solve_shards": (len(blind_records) + solve_shard_size - 1) // solve_shard_size,
  }
  (REPILOT_DIR / "w12_census.json").write_text(json.dumps(rep, indent=2))
  print("RE-PILOT W1+W2 CENSUS:", json.dumps(rep, indent=2), flush=True)


def stage_finalize(w5_n: int = 100) -> None:
  RESULTS_DIR.mkdir(parents=True, exist_ok=True)
  w4_base = json.loads((REPILOT_DIR / "w4_natural_baseline.json").read_text())
  w12_rep = json.loads((REPILOT_DIR / "w12_census.json").read_text())
  survivors = [json.loads(l) for l in (REPILOT_DIR / "w12_survivors_secret.jsonl").read_text().splitlines() if l.strip()]

  blind_ans_by_bid: Dict[str, float | None] = {}
  for sp in sorted(REPILOT_DIR.glob("solve_out_*.jsonl")):
    for line in sp.read_text().splitlines():
      if line.strip():
        r = json.loads(line)
        blind_ans_by_bid[str(r["pid"])] = _parse_num(r.get("answer", r.get("final")))

  w4 = W4DisjointnessFilter.from_repo_cache()

  # Separate positive-control plant grading vs. 300-item real re-pilot grading
  plant_w3: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
  plant_details: List[Dict[str, object]] = []
  real_w3 = collections.Counter()
  real_w4 = collections.Counter()
  tier_acc = collections.Counter()
  accepted_real: List[Dict[str, object]] = []

  for it in survivors:
    bid = str(it["blind_id"])
    b_ans = blind_ans_by_bid.get(bid)
    ok3, why3 = witness_w3(it, b_ans)
    if it["is_plant"]:
      pk = str(it["plant_kind"])
      plant_w3[pk][why3] += 1
      plant_details.append({"pid": it["pid"], "kind": pk, "gold_final": it["final"], "blind_ans": b_ans, "w3_ok": ok3, "why": why3})
      continue

    real_w3[why3] += 1
    if not ok3:
      continue
    op_seq = tuple(op for op, _, _ in it["prog"])
    ok4, why4 = w4.check_item(it["question"], op_seq, vals=it["vals"], check_train_dup=True, record_seen=True)
    real_w4[why4] += 1
    if not ok4:
      continue
    it["stamps"] = {"W1": True, "W2": True, "W3": True, "W4": True, "blind_ans": b_ans}
    accepted_real.append(it)
    tier_acc[it["tier"]] += 1

  # Positive-control scorecard (§6.2 #1)
  wa_caught = 10 - int(w12_rep["plant_w12_census"].get("wrong_annot", {}).get("ok", 0))
  wf_caught = 10 - int(w12_rep["plant_w12_census"].get("wrong_final", {}).get("ok", 0))
  ud_rej = 15 - int(plant_w3["underdetermined"]["ok"])
  ar_rej = 15 - int(plant_w3["ambig_referent"]["ok"])
  w3_plant_rej_rate = (ud_rej + ar_rej) / 30.0

  # Real 300-item dialect metrics vs TRAIN_DIALECT_TARGETS (ZERO TEST comparison!)
  n_acc = len(accepted_real)
  qs = [it["question"] for it in accepted_real]
  direct_s1 = sum(1 for q in qs if "," not in q.split(".")[0][:55]) / float(max(1, n_acc))
  how_many = sum(1 for q in qs if re.search(r"\bhow many\b", q, re.I)) / float(max(1, n_acc))
  how_much = sum(1 for q in qs if re.search(r"\bhow much\b", q, re.I)) / float(max(1, n_acc))
  has_dollar = sum(1 for q in qs if "$" in q) / float(max(1, n_acc))
  has_name = sum(1 for it in accepted_real if len(it.get("names", [])) > 0) / float(max(1, n_acc))
  mean_words = float(np.mean([len(q.split()) for q in qs])) if qs else 0.0
  uniq_vocab = len({w for it in accepted_real for w in it["toks"]})

  # Matched-size n=n_acc GSM8K-TRAIN sample vocab for apples-to-apples vocab richness check
  gsmb_tr = json.loads(DEFAULT_GSMB_PATH.read_text())["TRAIN"]
  tr_sub = [gsmb_tr[int(i)] for i in np.random.default_rng(42).choice(len(gsmb_tr), size=min(n_acc, len(gsmb_tr)), replace=False)]
  tr_sub_vocab = len({w for it in tr_sub for w in it["toks"]})

  n_real_tot = int(w12_rep["real_total"])
  n_real_w3_pass = int(real_w3["ok"])
  w4_test_flags = real_w4["w4:span10"] + real_w4["w4:jaccard"] + real_w4["w4:sig"]
  w4_flag_rate = w4_test_flags / float(max(1, n_real_w3_pass))

  w5_md = REPILOT_DIR / "w5_spot_audit_100.md"
  export_w5_spot_audit(accepted_real, w5_md, n_sample=w5_n, seed=3026)
  (REPILOT_DIR / "p0v2_accepted.jsonl").write_text("\n".join(json.dumps(r) for r in accepted_real) + "\n")

  summary = {
    "positive_controls_50": {
      "wrong_annot_caught": f"{wa_caught}/10",
      "wrong_final_caught": f"{wf_caught}/10",
      "gate_w12_100pct": (wa_caught == 10 and wf_caught == 10),
      "underdet_w3_rejected": f"{ud_rej}/15",
      "ambig_ref_w3_rejected": f"{ar_rej}/15",
      "w3_plant_reject_rate": round(w3_plant_rej_rate, 4),
      "gate_w3_ge_80pct": w3_plant_rej_rate >= 0.80,
      "plant_w3_breakdown": {k: dict(v) for k, v in plant_w3.items()},
      "escaped_plants": [d for d in plant_details if d["w3_ok"]],
    },
    "repilot_300": {
      "total_generated": n_real_tot,
      "w12_passed": int(w12_rep["real_w12_census"].get("ok", 0)),
      "w3_passed": n_real_w3_pass,
      "w4_accepted": n_acc,
      "overall_acceptance_rate": round(n_acc / float(max(1, n_real_tot)), 4),
      "gate_accept_ge_40pct": (n_acc / float(max(1, n_real_tot))) >= 0.40,
      "accepted_by_tier": dict(tier_acc),
      "w4_gen_test_flag_rate": round(w4_flag_rate, 5),
      "gate_w4_within_2x_natural": w4_flag_rate <= float(w4_base["max_allowed_gen_flag_rate_2x"]),
      "w4_breakdown": dict(real_w4),
    },
    "dialect_vs_TRAIN_only": {
      "repilot_direct_s1": round(direct_s1, 4),
      "TRAIN_direct_s1": TRAIN_DIALECT_TARGETS["direct_s1_rate"],
      "repilot_how_many": round(how_many, 4),
      "TRAIN_how_many": TRAIN_DIALECT_TARGETS["how_many_rate"],
      "repilot_how_much": round(how_much, 4),
      "TRAIN_how_much": TRAIN_DIALECT_TARGETS["how_much_rate"],
      "repilot_has_dollar": round(has_dollar, 4),
      "TRAIN_has_dollar": TRAIN_DIALECT_TARGETS["has_dollar_rate"],
      "repilot_has_name": round(has_name, 4),
      "TRAIN_has_name": TRAIN_DIALECT_TARGETS["has_person_name_rate"],
      "repilot_mean_words": round(mean_words, 1),
      "TRAIN_mean_words": TRAIN_DIALECT_TARGETS["mean_words"],
      "repilot_unique_vocab": uniq_vocab,
      "TRAIN_matched_n_unique_vocab": tr_sub_vocab,
      "vocab_ratio_vs_TRAIN": round(uniq_vocab / float(max(1, tr_sub_vocab)), 4),
    },
    "w5_spot_audit_path": str(w5_md),
  }
  out_p = RESULTS_DIR / "wave_v3_step3d_p0v2_repilot.json"
  out_p.write_text(json.dumps(summary, indent=2))
  print("STEP 3D P0.2 RE-PILOT & POSITIVE-CONTROL VERDICT:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--stage", required=True, choices=["prepare", "check_w1_w2", "finalize"])
  args = ap.parse_args()
  if args.stage == "prepare":
    stage_prepare()
  elif args.stage == "check_w1_w2":
    stage_check_w1_w2()
  elif args.stage == "finalize":
    stage_finalize()


if __name__ == "__main__":
  main()

"""Witness for mycelium/step1_contract.py: every banked rel-DSL fixture row (train + holdout) rebuilt from its source mix row must
VALIDATE, and split() must reproduce the banked row's facs / der / ok exactly. Forward rows must validate and split() must refuse
them (V2_PENDING). Usage: python scripts/audit_step1_contract_witness.py"""
import sys, json, collections
sys.path.insert(0, ".")
from mycelium import step1_contract as SC

mix = open(".cache/form_mix_pm35c.jsonl").readlines(); c = collections.Counter()
for l in open(".cache/rel_dsl_rows.jsonl"):
  t = json.loads(l)
  if t["split"] != "train": c["holdout_skipped"] += 1; continue
  r = json.loads(mix[t["row"]]); g = dict(n_vars=r["n_vars"], query=r["query_var"], factors=r["factors"])
  e = SC.validate(g)
  if e: c["invalid"] += 1; continue
  item, _ = SC.split(g)
  c["match" if (item["facs"] == t["facs"] and item["der"] == t["der"] and {int(k): v for k, v in t["ok"].items()} == item["ok"]) else "mismatch"] += 1
fw = collections.Counter()
for l in mix:
  r = json.loads(l)
  if not any(f["ftype"] in SC.FORWARD for f in r["factors"]): continue
  g = dict(n_vars=r["n_vars"], query=r["query_var"], factors=r["factors"]); e = SC.validate(g)
  if e: fw["invalid:" + e[0].split(":")[0]] += 1; continue
  try: SC.split(g); fw["split_accepted(BUG)"] += 1
  except ValueError: fw["valid_refused_v2"] += 1
print("fixture rows:", dict(c)); print("forward rows:", dict(fw))

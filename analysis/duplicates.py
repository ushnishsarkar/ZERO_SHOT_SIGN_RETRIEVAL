"""Exact duplicate recordings in the target populations (data note, Section 3).

    python analysis/duplicates.py      # writes analysis/duplicates.json

Two clips are duplicates if their cached landmarks (positions and validity
masks) are byte-identical (verify_independent.dup_codes). For every
population: number of duplicate groups and clips, groups whose labels
disagree, groups whose signers disagree, and groups split across the
dataset's own splits. If verify_independent.json exists, the effect of
removing a query's duplicates from the gallery on Hit@1 (dedup_pess -
recomputed_pess) is summarised per population over all runs and protocols.
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import verify_independent as V  # noqa: E402
from data import Bank  # noqa: E402
from evaluate import POPULATIONS  # noqa: E402

out = {}
for pop in V.POPS:
    code, uids = V.dup_codes(pop)
    bname, keep = POPULATIONS[pop]
    b = Bank(bname)
    meta = [m for m in b.meta if keep(m)]
    assert [m["uid"] for m in meta] == uids
    groups = collections.defaultdict(list)
    for k, c in enumerate(code):
        groups[int(c)].append(k)
    dup = [g for g in groups.values() if len(g) > 1]
    out[pop] = {"clips": len(uids), "groups": len(dup), "dup_clips": sum(len(g) for g in dup),
                "groups_label_conflict": sum(len({meta[k]["label"] for k in g}) > 1 for g in dup),
                "groups_signer_differs": sum(len({meta[k].get("signer") for k in g}) > 1 for g in dup),
                "groups_cross_split": sum(len({meta[k].get("split") for k in g}) > 1 for g in dup)}

vi = os.path.join(HERE, "verify_independent.json")
if os.path.exists(vi):
    rep = json.load(open(vi))
    for pop in V.POPS:
        d = [v["dedup_pess"] - v["recomputed_pess"] for r in rep.values() if "error" not in r
             for k, v in r.items() if k.startswith(pop + "/")]
        out[pop]["dedup_effect"] = {"cells": len(d), "min": min(d), "max": max(d)} if d else None
    out["runs_checked"] = sum("error" not in r for r in rep.values())

json.dump(out, open(os.path.join(HERE, "duplicates.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

"""Facts about the CISLR evaluation used in the manuscript text -> analysis/cislr_facts.json.

    python analysis/cislr_facts.py     (after eval_dictionary.py and analysis/verify_cislr.py)

Split sizes from the CSVs, NPZ counts, videos taken by the header-tolerant
extractor (and by how many frames their headers overstate the decodable
count), queries that share a source video with their dictionary entry, and the
Hit@1 change when the header-tolerant videos are left out (verify_cislr.json).
"""
import csv
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.environ.get("HYPRET_CISLR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cislr"))  # as paths.CISLR
TOL = "9c938ab6"


def table(name):
    with open(os.path.join(C, name), newline="") as f:
        return [(r["uid"], r["gloss"].strip().lower()) for r in csv.DictReader(f)]


proto, test = table("prototype.csv"), table("test.csv")
P = dict((g, u) for u, g in proto)
yt = lambda u: re.sub(r"_\d+$", "", u)  # noqa: E731  (CISLR ids: <YouTube id>[_<segment>])
out = {"n_words": len(P), "n_gallery": len(proto), "n_queries": len(test),
       "queries_same_source_video": sum(yt(u) == yt(P[g]) for u, g in test)}
short = []
for part in ("gallery", "queries"):
    files = glob.glob(os.path.join(C, "eval", f"{part}_npz", "**", "*.npz"), recursive=True)
    out[f"npz_{part}"] = len(files)
    n = 0
    for f in files:
        m = json.loads(str(np.load(f)["metadata_json"]))
        if m["identity"]["extractor"]["code_sha256"].startswith(TOL):
            n += 1
            short.append(m["container_frame_count"] - m["frame_count"])
    out[f"hdrtol_{part}"] = n
out["hdrtol_overstated_frames"] = {"min": int(min(short)), "median": float(np.median(short)), "max": int(max(short))}
V = json.load(open(os.path.join(HERE, "verify_cislr.json")))
runs = {k: v for k, v in V.items() if isinstance(v, dict) and "recomputed" in v}
d = [v["recomputed"]["hit@1_clean"] - v["recomputed"]["hit@1"] for v in runs.values()]
out["verify"] = {"runs": len(runs), "all_ok": all(v["ok"] for v in runs.values()),
                 "ties": sum(v["ties_with_true"] for v in runs.values()),
                 "clean_queries": V["n_clean_queries"], "clean_minus_all_hit1": {"min": min(d), "max": max(d)}}
json.dump(out, open(os.path.join(HERE, "cislr_facts.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

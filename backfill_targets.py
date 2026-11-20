"""Bring finished runs up to the current evaluation: populations missing
from the results file are added; populations scored before the current
protocols/metrics existed (no 31-way protocol or MRR) are rescored. Results
are merged into the run's existing file, never dropped.

    python backfill_targets.py [--runs runs] [--only RUN ...]
"""
import argparse
import glob
import json
import os
import subprocess
import sys

from evaluate import DEFAULT_POPULATIONS, NATIVE, POPULATIONS, TRIAL_PROTOCOLS

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
for d in sorted(glob.glob(os.path.join(a.runs, "*/"))):
    d = d.rstrip("/")
    if a.only and os.path.basename(d) not in a.only:
        continue
    # pilot runs have v1 results.json plus results_v2.json; later runs v2 results.json
    for out, ev in (("results_v2.json", "eval_v2"), ("results.json", "eval")):
        f = os.path.join(d, out)
        if os.path.exists(f) and "whole-xs" in json.load(open(f)).get("asl_test", {}):
            break
    else:
        continue
    res = json.load(open(f))
    current = lambda r: all(p in r for p in TRIAL_PROTOCOLS) and "mrr" in r.get("whole", {})
    stale = [p for p in DEFAULT_POPULATIONS if p not in res or not current(res[p])]
    if stale:  # rescore these populations completely
        print(f"{d}: {' '.join(stale)}", flush=True)
        subprocess.run([sys.executable, "evaluate.py", "--run", d, "--out", out, "--eval-dir", ev,
                        "--merge", "--populations", *stale], check=True)
        res = json.load(open(f))
    # protocols added later (dictionary-style) are scored on their own
    want = lambda p: ["dict", "dict-xs"] + (["dict-native"] if p in NATIVE else [])
    lacking = [p for p in DEFAULT_POPULATIONS if any(x not in res.get(p, {}) for x in want(p))]
    if lacking:
        print(f"{d}: dictionary protocols for {' '.join(lacking)}", flush=True)
        subprocess.run([sys.executable, "evaluate.py", "--run", d, "--out", out, "--eval-dir", ev,
                        "--merge", "--populations", *lacking,
                        "--protocols", "dict", "dict-xs", "dict-native"], check=True)

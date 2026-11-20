"""Collect v2 results of all runs into tables and paired trial-level tests.

    python compile_results.py [--runs runs] [--out runs/summary]

Writes summary.csv (one row per run x population x protocol) and
paired.csv (Wilcoxon signed-rank over the saved trials for chosen contrasts).
The trial-level test measures evaluation-sample noise only; seed-to-seed
training noise needs the multi-seed runs.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

POPS = ["asl_test", "autsl", "slovo", "include", "lsa64", "wlpsl", "ssl"]
PROTOS = ["whole", "whole-xs", "native", "4+1", "4+1-xs", "1+1", "1+1-xs",
          "31w-4+1", "31w-4+1-xs", "31w-1+1", "31w-1+1-xs"]
METRICS = ["hit@1", "hit@5", "hit@10", "map", "mrr", "rprec", "map@r"]
CONTRASTS = [  # (a, b): is a better than b?
    ("H-G_u0_s0", "E-G_u0_s0"), ("H-G_u0_s0", "S-G_u0_s0"), ("E-G_u0_s0", "S-G_u0_s0"),
    ("H-P_u0_s0", "E-P_u0_s0"), ("H-P_u0_s0", "S-P_u0_s0"), ("S-P_u0_s0", "S-G_u0_s0"),
    ("H-F_u0_s0", "H-P_u0_s0"), ("H-T_u0_m0.3_s0", "H-P_u0_s0"), ("H-T_u0_m0.3_s0", "S-P_u0_s0"),
    ("G-R_u0_m0.3_s0", "S-G_u0_s0"),
    ("S-G_u0.1_s0", "S-G_u0_s0"), ("H-P_u0.1_s0", "H-P_u0_s0"),
]


def load(runs):
    out = {}
    for d in sorted(glob.glob(os.path.join(runs, "*/"))):
        name = os.path.basename(d.rstrip("/"))
        for res, trials in (("results_v2.json", "eval_v2"), ("results.json", "eval")):
            f, t = os.path.join(d, res), os.path.join(d, trials, "per_trial.json")
            if os.path.exists(f) and os.path.exists(t):
                r = json.load(open(f))
                if "whole-xs" in r.get("asl_test", {}):
                    out[name] = (r, json.load(open(t)))
                    break
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/summary")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.runs)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "best_epoch", "population", "protocol"] + METRICS + [m + "_sd" for m in METRICS])
        for name, (r, _) in runs.items():
            for pop in POPS:
                for p in PROTOS:
                    if p in r.get(pop, {}):
                        x = r[pop][p]
                        w.writerow([name, r.get("best_epoch"), pop, p] + [x.get(m, "") for m in METRICS]
                                   + [x.get(m + "_sd", "") for m in METRICS])
    with open(os.path.join(a.out, "paired.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "population", "protocol", "metric", "mean_diff", "wins_a", "wins_b", "p"])
        for ra, rb in CONTRASTS:
            if ra not in runs or rb not in runs:
                continue
            for pop in [p for p in POPS if p in runs[ra][1] and p in runs[rb][1]]:
                for p in ["4+1-xs", "1+1-xs"]:
                    for m in ["hit@1", "map"]:
                        x, y = np.array(runs[ra][1][pop][p][m]), np.array(runs[rb][1][pop][p][m])
                        d = x - y
                        pv = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
                        w.writerow([ra, rb, pop, p, m, d.mean(), (d > 0).sum(), (d < 0).sum(), pv])
    print(f"{len(runs)} runs -> {a.out}")

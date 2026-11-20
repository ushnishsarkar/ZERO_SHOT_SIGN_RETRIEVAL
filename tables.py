"""Markdown tables from runs/summary/summary.csv (run compile_results.py first).

    python tables.py [--protocols whole-xs 4+1-xs 1+1-xs 31w-1+1-xs] [--metric hit@1]
                     [--filter _u0_s0] [--seeds]

--seeds groups runs that differ only in _s<seed> and prints mean ± SD over seeds.
"""
import argparse
import csv
import re
from collections import defaultdict

import numpy as np

POPS = ["asl_test", "autsl", "slovo", "include", "lsa64", "wlpsl", "ssl"]
SHORT = {"asl_test": "ASL", "autsl": "AUTSL", "slovo": "Slovo", "include": "INCLUDE",
         "lsa64": "LSA64", "wlpsl": "WLPSL", "ssl": "SSL"}
ORDER = ["untrained", "S-G", "E-G", "H-G", "S-P", "E-P", "H-P", "S-F", "E-F", "H-F",
         "S-T", "E-T", "H-T", "G-R"]

ap = argparse.ArgumentParser()
ap.add_argument("--summary", default="runs/summary/summary.csv")
ap.add_argument("--protocols", nargs="+", default=["whole-xs", "4+1-xs", "1+1-xs", "31w-1+1-xs"])
ap.add_argument("--metric", default="hit@1")
ap.add_argument("--filter", default="", help="regex runs must match")
ap.add_argument("--seeds", action="store_true")
a = ap.parse_args()

vals = defaultdict(list)  # (group, pop, protocol) -> values
for r in csv.DictReader(open(a.summary)):
    if not re.search(a.filter, r["run"]) or r[a.metric] == "":
        continue
    group = re.sub(r"_s\d+$", "", r["run"]) if a.seeds else r["run"]
    vals[(group, r["population"], r["protocol"])].append(float(r[a.metric]))
groups = sorted({g for g, _, _ in vals},
                key=lambda g: (next((i for i, o in enumerate(ORDER) if g.startswith(o)), 99), g))
scale = 1 if a.metric.startswith("hit") else 100
for proto in a.protocols:
    print(f"\n### {a.metric} — {proto}" + (" (mean ± SD over seeds, n)" if a.seeds else ""))
    print("| run | " + " | ".join(SHORT[p] for p in POPS) + " |")
    print("|---|" + "---|" * len(POPS))
    cols = {p: [np.mean(vals[(g, p, proto)]) * scale for g in groups if vals.get((g, p, proto))] for p in POPS}
    for g in groups:
        cells = []
        for p in POPS:
            v = vals.get((g, p, proto))
            if not v:
                cells.append("–")
                continue
            m = np.mean(v) * scale
            txt = f"{m:.1f}" + (f" ± {np.std(v, ddof=1) * scale:.1f}" if a.seeds and len(v) > 1 else "")
            if a.seeds:
                txt += f" ({len(v)})"
            best = g != "untrained" and not g.startswith("untrained") and m == max(
                x for gg, x in zip([gg for gg in groups if vals.get((gg, p, proto))], cols[p])
                if not gg.startswith("untrained"))
            cells.append(f"**{txt}**" if best else txt)
        print(f"| {g} | " + " | ".join(cells) + " |")

"""Count training runs and distinct configurations in runs/ by family -> analysis/run_counts_v4.json (manuscript v4).
run_counts.py (kept) predates the controls; this version also assigns the control families and counts the SignCLIP
method runs, which have no config.json.

    python analysis/run_counts_v4.py

A run is a directory with config.json (smoke runs excluded); a configuration is a run tag without its _s<seed> suffix.
"""
import glob
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAM = [  # first match wins
    ("main_grid", lambda b, d: re.fullmatch(r"[SEH]-[GPFT]_u0(_Linfonce)?(_X)?", b)),
    ("source", lambda b, d: "_SRC" in b),
    ("batch_composition", lambda b, d: re.search(r"_K\d+_P\d+$", b)),
    ("clips_per_sign", lambda b, d: re.search(r"_K\d+$", b)),
    ("fixed_curvature", lambda b, d: b.endswith("_C1")),
    ("norm_bound", lambda b, d: re.search(r"_R[\d.e+]+$", b)),
    ("part_models", lambda b, d: "_NO" in b),
    ("frames", lambda b, d: re.search(r"_F\d+", b)),
    ("proxynca_lr_check", lambda b, d: "Lproxynca_PL1" in b),
    ("proxynca", lambda b, d: "Lproxynca" in b),
    ("ce", lambda b, d: "Lce" in b),
    ("tau_sweep", lambda b, d: re.search(r"_T0\.\d+", b)),
    ("dim_sweep", lambda b, d: d.get("dim", 128) != 128),
    ("other", lambda b, d: True),
]
runs, cfgs = defaultdict(int), defaultdict(set)
for f in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "config.json"))):
    d = json.load(open(f))
    if d.get("smoke"):
        continue
    base = re.sub(r"_s\d+$", "", os.path.basename(os.path.dirname(f)))
    fam = next(k for k, m in FAM if m(base, d))
    runs[fam] += 1
    cfgs[fam].add(base)
sc = glob.glob(os.path.join(ROOT, "runs", "SignCLIP_noface_s*", "results.json"))
runs["signclip"], cfgs["signclip"] = len(sc), {"SignCLIP_noface"}
out = {"runs": dict(sorted(runs.items())), "configurations": {k: len(v) for k, v in sorted(cfgs.items())}}
out["total_runs"] = sum(runs.values())
out["total_configurations"] = sum(out["configurations"].values())
assert runs["main_grid"] == 48 * 3 + 24 * 5 and out["configurations"]["main_grid"] == 48, out
json.dump(out, open(os.path.join(HERE, "run_counts_v4.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

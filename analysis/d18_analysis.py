"""D18: clips per sign versus signs per batch. See ANALYSIS_PLAN.md D18.

    python analysis/d18_analysis.py   ->  analysis/d18.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402
from v3_facts import g  # noqa: E402

S3 = (0, 1, 2)
CFG = {"SupCon K4 P32": "S-G_u0", "SupCon K8 P32": "S-G_u0_K8_P32", "SupCon K4 P16": "S-G_u0_K4_P16",
       "SupCon K8 P16": "S-G_u0_K8", "SupCon K2 P64": "S-G_u0_K2",
       "InfoNCE K4 P32": "S-G_u0_Linfonce", "InfoNCE K8 P32": "S-G_u0_Linfonce_K8_P32", "InfoNCE K8 P16": "S-G_u0_Linfonce_K8"}

if __name__ == "__main__":
    rng = np.random.default_rng(18)
    out = {"levels": {}, "contrasts": {}}
    for p in ("1+1-xs", "whole-xs"):
        G = {k: g(v, S3, p) for k, v in CFG.items()}
        for k, v in G.items():
            out["levels"].setdefault(k, {})[p] = float(v.mean())
        C = {"1. SupCon, K 8 vs 4 at P = 32": G["SupCon K8 P32"] - G["SupCon K4 P32"],
             "2. SupCon, K 8 vs 4 at P = 16": G["SupCon K8 P16"] - G["SupCon K4 P16"],
             "3. SupCon, P 32 vs 16 at K = 4": G["SupCon K4 P32"] - G["SupCon K4 P16"],
             "4a. InfoNCE - SupCon at K8 P32": G["InfoNCE K8 P32"] - G["SupCon K8 P32"],
             "4b. change of InfoNCE - SupCon, K8 P32 vs K4 P32": (G["InfoNCE K8 P32"] - G["SupCon K8 P32"])
             - (G["InfoNCE K4 P32"] - G["SupCon K4 P32"])}
        for k, d in C.items():
            lo, hi = A.boot_ci(d, rng)
            out["contrasts"].setdefault(k, {})[p] = {"diff": float(d.mean()), "ci": [float(lo), float(hi)]}
    json.dump(out, open(os.path.join(HERE, "d18.json"), "w"), indent=1)
    for k, v in out["levels"].items():
        print(f"{k:16s} 1+1 {v['1+1-xs']:6.2f} whole {v['whole-xs']:6.2f}")
    for k, v in out["contrasts"].items():
        print(f"{k:50s}", *(f"{p}: {v[p]['diff']:+.2f} [{v[p]['ci'][0]:+.2f}, {v[p]['ci'][1]:+.2f}]" for p in v))

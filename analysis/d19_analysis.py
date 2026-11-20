"""D19: training-source swap (ASL-Citizen vs AUTSL). See ANALYSIS_PLAN.md D19.

    python analysis/d19_analysis.py   ->  analysis/d19.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402

SEEDS = (0, 1, 2)
SHARED = ["slovo", "include", "lsa64", "wlpsl", "ssl"]  # AUTSL is in-corpus for the AUTSL source
PROTOS = ("1+1-xs", "whole-xs")
CFG = {"reference, ASL-Citizen": "S-G_u0", "reference, AUTSL": "S-G_u0_SRCautsl",
       "best, ASL-Citizen": "H-G_u0_Linfonce_X", "best, AUTSL": "H-G_u0_Linfonce_X_SRCautsl"}


def g(tag, proto, targets=SHARED):
    rows = []
    for s in SEEDS:
        r = A.load(f"{tag}_s{s}")
        assert r is not None, (tag, s)
        rows.append([r[t][proto]["hit@1"] for t in targets])
    return np.array(rows, float)


if __name__ == "__main__":
    rng = np.random.default_rng(19)
    out = {"targets": SHARED, "levels": {}, "per_target": {}, "contrasts": {}, "asl_test": {}}
    for p in PROTOS:
        G = {k: g(v, p) for k, v in CFG.items()}
        for k, v in G.items():
            out["levels"].setdefault(k, {})[p] = float(v.mean())
            out["per_target"].setdefault(k, {})[p] = dict(zip(SHARED, v.mean(0).round(2).tolist()))
        C = {"1. reference: ASL-Citizen - AUTSL source": G["reference, ASL-Citizen"] - G["reference, AUTSL"],
             "2. best: ASL-Citizen - AUTSL source": G["best, ASL-Citizen"] - G["best, AUTSL"],
             "3. AUTSL source: best - reference": G["best, AUTSL"] - G["reference, AUTSL"]}
        for k, d in C.items():
            lo, hi = A.boot_ci(d, rng)
            out["contrasts"].setdefault(k, {})[p] = {"diff": float(d.mean()), "ci": [float(lo), float(hi)],
                                                      "excludes_0": bool(lo > 0 or hi < 0)}
    # descriptive: reverse direction, AUTSL-trained models on ASL-Citizen test
    for k, v in CFG.items():
        out["asl_test"][k] = {p: float(g(v, p, ["asl_test"]).mean()) for p in ("whole-xs",)}
    json.dump(out, open(os.path.join(HERE, "d19.json"), "w"), indent=1)
    for k, v in out["levels"].items():
        print(f"{k:24s} 1+1 {v['1+1-xs']:6.2f} whole {v['whole-xs']:6.2f}  asl_test whole {out['asl_test'][k]['whole-xs']:6.2f}")
        print("   ", out["per_target"][k]["1+1-xs"])
    for k, v in out["contrasts"].items():
        print(f"{k:44s}", *(f"{p}: {v[p]['diff']:+.2f} [{v[p]['ci'][0]:+.2f}, {v[p]['ci'][1]:+.2f}]" for p in v))

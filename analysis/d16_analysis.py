"""D16: curvature versus norm bound, second pass. See ANALYSIS_PLAN.md D16.

    python analysis/d16_analysis.py   ->  analysis/d16.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "runs")
SEEDS = (0, 1, 2)
PROTOS = ("1+1-xs", "whole-xs")

CONTRASTS = [
    # D16b: relaxing the Euclidean bound
    ("E-G separated: r = 4.6 - r = 2.3", "E-G_u0_Linfonce_X_R4.6", "E-G_u0_Linfonce_X"),
    ("E-G separated: unbounded - r = 2.3", "E-G_u0_Linfonce_X_R1e+06", "E-G_u0_Linfonce_X"),
    ("E-G joint: unbounded - r = 2.3", "E-G_u0_Linfonce_R1e+06", "E-G_u0_Linfonce"),
    ("separated: H-G - E-G (r = 2.3)", "H-G_u0_Linfonce_X", "E-G_u0_Linfonce_X"),
    ("separated: H-G - E-G (r = 4.6)", "H-G_u0_Linfonce_X", "E-G_u0_Linfonce_X_R4.6"),
    ("separated: H-G - E-G (unbounded)", "H-G_u0_Linfonce_X", "E-G_u0_Linfonce_X_R1e+06"),
    ("joint: H-G - E-G (r = 2.3)", "H-G_u0_Linfonce", "E-G_u0_Linfonce"),
    ("joint: H-G - E-G (unbounded)", "H-G_u0_Linfonce", "E-G_u0_Linfonce_R1e+06"),
    # D16a: learning the curvature, SupCon
] + [(f"{h} SupCon: learned c - fixed c = 1", f"{h}_u0", f"{h}_u0_C1") for h in ("H-G", "H-P", "H-F", "H-T")]


def g(tag, proto):
    rows = []
    for s in SEEDS:
        r = A.load(f"{tag}_s{s}")
        assert r is not None, (tag, s)
        rows.append([r[t][proto]["hit@1"] for t in A.TARGETS])
    return np.array(rows, float)


def last(tag, s):
    rows = [json.loads(x) for x in open(os.path.join(RUNS, f"{tag}_s{s}", "history.jsonl")) if x.strip()]
    return rows[-1]


def main():
    rng = np.random.default_rng(0)
    out = {"contrasts": [], "means": {}, "train_stats": {}}
    tags = sorted({t for _, a, b in CONTRASTS for t in (a, b)})
    for t in tags:
        out["means"][t] = {p: float(g(t, p).mean()) for p in PROTOS}
        st = [last(t, s) for s in SEEDS]
        out["train_stats"][t] = {"clipped": [x.get("clipped") for x in st],
                                 "scale": [x.get("scale") for x in st]}
    for name, a, b in CONTRASTS:
        row = {"contrast": name, "a": a, "b": b}
        for p in PROTOS:
            d = g(a, p) - g(b, p)
            lo, hi = A.boot_ci(d, rng)
            row[p] = {"diff": float(d.mean()), "ci": [float(lo), float(hi)], "excludes_0": bool(lo > 0 or hi < 0)}
        out["contrasts"].append(row)
    import torch
    import torch.nn.functional as F
    out["learned_c"] = {}
    for t in ("H-G_u0", "H-P_u0", "H-F_u0", "H-T_u0"):
        vals = []
        for s in SEEDS:
            sd = torch.load(os.path.join(RUNS, f"{t}_s{s}", "best.pt"), map_location="cpu", weights_only=False)
            sd = sd.get("model", sd)
            vals.append(float(F.softplus(sd["head.c_raw"]).clamp(1e-3, 10)))
        out["learned_c"][t] = vals
    json.dump(out, open(os.path.join(HERE, "d16.json"), "w"), indent=1)
    for t, m in out["means"].items():
        print(f"{t:28s} 1+1 {m['1+1-xs']:6.2f}  whole {m['whole-xs']:6.2f}  clipped {out['train_stats'][t]['clipped']}")
    for r in out["contrasts"]:
        print(f"{r['contrast']:42s}", *(f"{p}: {r[p]['diff']:+.2f} [{r[p]['ci'][0]:+.2f}, {r[p]['ci'][1]:+.2f}]" for p in PROTOS))


if __name__ == "__main__":
    main()

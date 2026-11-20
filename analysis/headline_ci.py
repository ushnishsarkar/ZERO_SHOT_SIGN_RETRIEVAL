"""D14 / M4b: paired crossed-bootstrap intervals (seeds x targets, analysis.boot_ci) for the headline one-shot
effects named in the abstract and conclusions, on 1+1-xs Hit@1 (and whole-xs Hit@1 for reference).

    python analysis/headline_ci.py   ->  analysis/headline_ci.json

Configurations are run tags without the seed suffix; deterministic references (DTW, OpenHands) are paired with
every seed, as in the main analysis (plan deviation D1).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402

REFS = ("baseline_dtw-isa", "baseline_openhands-slgcn")
PROTOS = ("1+1-xs", "whole-xs")


def grid(tag, seeds, proto):
    rows = []
    for s in seeds:
        r = A.load(tag if tag in REFS else f"{tag}_s{s}")
        if r is None:
            raise FileNotFoundError(tag, s)
        rows.append([r[t][proto]["hit@1"] for t in A.TARGETS])
    return np.array(rows, float)


S3, S8 = (0, 1, 2), tuple(range(8))
CONTRASTS = [
    ("reference vs best learning-free", "S-G_u0", "baseline_dtw-isa", S3),
    ("reference vs OpenHands SL-GCN", "S-G_u0", "baseline_openhands-slgcn", S3),
    ("InfoNCE - SupCon (S-G, joint)", "S-G_u0_Linfonce", "S-G_u0", S8),
    ("separated - joint (S-G, SupCon)", "S-G_u0_X", "S-G_u0", S3),
    ("separated - joint (S-G, InfoNCE)", "S-G_u0_Linfonce_X", "S-G_u0_Linfonce", S3),
    ("InfoNCE + separated - reference (S-G)", "S-G_u0_Linfonce_X", "S-G_u0", S3),
    ("best (H-G InfoNCE separated) - reference", "H-G_u0_Linfonce_X", "S-G_u0", S3),
    ("H - S in the best configuration", "H-G_u0_Linfonce_X", "S-G_u0_Linfonce_X", S3),
    ("H - E in the best configuration", "H-G_u0_Linfonce_X", "E-G_u0_Linfonce_X", S3),
] + [(f"{g1} - {g2} ({h}, {l}, joint, 8 seeds)", f"{g1}-{h}_u0{'' if l == 'supcon' else '_Linfonce'}",
      f"{g2}-{h}_u0{'' if l == 'supcon' else '_Linfonce'}", S8)
     for l in ("supcon", "infonce") for h in "GPFT" for g1, g2 in (("H", "E"), ("H", "S"), ("E", "S"))]


def main():
    rng = np.random.default_rng(0)
    out = []
    for name, a, b, seeds in CONTRASTS:
        row = {"contrast": name, "a": a, "b": b, "seeds": len(seeds)}
        for proto in PROTOS:
            if proto != "1+1-xs" and "dtw" in b:  # DTW references are scored on the trial protocols only
                row[proto] = None
                continue
            ga, gb = grid(a, seeds, proto), grid(b, seeds, proto)
            d = ga - gb
            lo, hi = A.boot_ci(d, rng)
            row[proto] = {"a": float(ga.mean()), "b": float(gb.mean()), "diff": float(d.mean()),
                          "ci": [float(lo), float(hi)], "targets_positive": int((d.mean(0) > 0).sum())}
        out.append(row)
        r = row["1+1-xs"]
        print(f"{name:52s} {r['a']:6.2f} {r['b']:6.2f} {r['diff']:+6.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] "
              f"{r['targets_positive']}/6", flush=True)
    json.dump(out, open(os.path.join(HERE, "headline_ci.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

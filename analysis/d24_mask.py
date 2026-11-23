"""D24: attention mask that blocks only body-hand attention (hands may attend to each other).

    python analysis/d24_mask.py   ->  analysis/d24.json

For S-G SupCon and H-G InfoNCE, seeds 0-2: joint encoder (no mask), full mask (_X) and hand-link mask (_XH).
Six-target mean cross-signer Hit@1 for 1+1-xs, 4+1-xs and whole-xs; contrasts paired by seed with the crossed
bootstrap of analysis.py (seeds x targets). Reading fixed in the analysis plan (D24).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402

CONFIGS = {"S-G, SupCon": "S-G_u0", "H-G, InfoNCE": "H-G_u0_Linfonce"}
MASKS = {"joint": "", "hand-link": "_XH", "full": "_X"}
PROTOS = ("1+1-xs", "4+1-xs", "whole-xs")


def grid(tag, proto):
    return np.array([[A.load(f"{tag}_s{s}")[t][proto]["hit@1"] for t in A.TARGETS] for s in A.SEEDS])


def main():
    rng = np.random.default_rng(0)
    out = {"levels": {}, "per_target": {}, "contrasts": {}}
    for disp, base in CONFIGS.items():
        g = {m: {p: grid(base + suf, p) for p in PROTOS} for m, suf in MASKS.items()}
        out["levels"][disp] = {m: {p: float(g[m][p].mean()) for p in PROTOS} for m in MASKS}
        out["per_target"][disp] = {m: dict(zip(A.TARGETS, g[m]["1+1-xs"].mean(0).tolist())) for m in MASKS}
        for a, b in (("hand-link", "joint"), ("full", "hand-link"), ("full", "joint")):
            key = f"{disp}: {a} - {b}"
            out["contrasts"][key] = {}
            for p in PROTOS:
                d = g[a][p] - g[b][p]
                lo, hi = A.boot_ci(d, rng)
                out["contrasts"][key][p] = {"diff": float(d.mean()), "ci": [float(lo), float(hi)],
                                            "targets_positive": int((d.mean(0) > 0).sum())}
    # registered reading (D24), on the one-shot endpoint
    for disp in CONFIGS:
        hl, fh = out["contrasts"][f"{disp}: hand-link - joint"]["1+1-xs"], out["contrasts"][f"{disp}: full - hand-link"]["1+1-xs"]
        if fh["ci"][0] > 0:
            r = "blocking hand-hand attention contributes as well"
        elif fh["ci"][0] <= 0 <= fh["ci"][1] and hl["ci"][0] > 0:
            r = "gain attributed to blocking body-hand attention"
        else:
            r = "inconclusive"
        out.setdefault("reading", {})[disp] = r
    json.dump(out, open(os.path.join(HERE, "d24.json"), "w"), indent=1)
    print(json.dumps({"levels": out["levels"], "reading": out["reading"],
                      "contrasts": {k: {p: (round(v["diff"], 2), [round(x, 2) for x in v["ci"]]) for p, v in c.items()}
                                    for k, c in out["contrasts"].items()}}, indent=1))


if __name__ == "__main__":
    main()

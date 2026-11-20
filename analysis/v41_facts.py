"""D21: reporting checks for manuscript v4.1 (no training). See ANALYSIS_PLAN.md D21.

    CUDA_VISIBLE_DEVICES= python analysis/v41_facts.py   ->  analysis/v41_facts.json
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import analysis as A  # noqa: E402
import evaluate as ev  # noqa: E402
from data import Bank  # noqa: E402
from v3_facts import g  # noqa: E402

from paths import LANZA  # noqa: E402
LANZA_CELLS = os.path.join(LANZA, "paper_results", "cells")


def item1():
    banks = {n: Bank(n) for n in {ev.POPULATIONS[p][0] for p in A.TARGETS}}
    out = {}
    for name in A.TARGETS:
        pop = ev.Population(banks[ev.POPULATIONS[name][0]], name)
        by = defaultdict(list)
        for k, c in enumerate(pop.lab):
            by[c].append(k)
        # a sign is eligible if some query draw leaves >= 4 clips of other signers
        elig = [c for c, m in by.items() if any((pop.sig[m] != pop.sig[q]).sum() >= 4 for q in m)]
        qn, gsz, gsig, minpos = [], [], [], []
        for q, gal in pop.trials(4, True, 100):
            qn.append(len(q))
            for x in q:
                keep = gal[(pop.sig[gal] != pop.sig[x]) & (gal != x)]
                gsz.append(len(keep))
                gsig.append(len(set(pop.lab[keep].tolist())))
                minpos.append(int((pop.lab[keep] == pop.lab[x]).sum()))
        out[name] = {"signs": len(by), "signs_eligible": len(elig),
                     "queries_per_trial": [int(min(qn)), float(np.mean(qn)), int(max(qn))],
                     "gallery_clips_per_query": [int(min(gsz)), float(np.mean(gsz)), int(max(gsz))],
                     "gallery_signs_per_query": [int(min(gsig)), float(np.mean(gsig)), int(max(gsig))],
                     "min_positives_per_query": int(min(minpos))}
        assert min(minpos) >= 4, name
        print(name, out[name], flush=True)
    return out


def item2():
    rng = np.random.default_rng(21)
    out = {}
    for p in ("1+1-xs", "whole-xs"):
        G = {k: g(v, (0, 1, 2), p) for k, v in
             {"K8P32": "S-G_u0_K8_P32", "K4P32": "S-G_u0", "K8P16": "S-G_u0_K8", "K4P16": "S-G_u0_K4_P16"}.items()}
        d = (G["K8P32"] - G["K4P32"]) - (G["K8P16"] - G["K4P16"])
        lo, hi = A.boot_ci(d, rng)
        out[p] = {"diff": float(d.mean()), "ci": [float(lo), float(hi)], "excludes_0": bool(lo > 0 or hi < 0)}
    print("interaction", out)
    return out


def item3():
    acc = defaultdict(list)
    for f in glob.glob(os.path.join(LANZA_CELLS, "s[0-3]_standard_rawrecipients.json")):
        for r in json.load(open(f)):
            if r["k"] == 1 and r["method"] == "proto":
                acc[r["target"]].append((r["accuracy"], r["n_classes"]))
    out = {t: {"n": len(v), "mean": float(np.mean([a for a, _ in v])), "classes": [min(c for _, c in v),
                                                                                   max(c for _, c in v)]}
           for t, v in acc.items()}
    print("lanza", out)
    return out


def item4():
    TC = json.load(open(os.path.join(HERE, "tables_compact.json")))
    SC = json.load(open(os.path.join(HERE, "signclip_d15.json")))
    F = json.load(open(os.path.join(HERE, "fdmse_facts.json")))["transfer"]
    six = {r[0]: float(r[7]) for r in TC["transfer"]}
    six["SignCLIP method"] = SC["six_target"]["SignCLIP_noface"]["1+1-xs"]["mean"]
    key = {"Raw keypoints, cosine": "raw", "nDTWpp (Jiang et al., 2025)": "ndtw", "Angle DTW (Dong, 2026)": "isa",
           "Untrained encoder": "untrained", "OpenHands SL-GCN, WLASL": "oh-slgcn", "OpenHands ST-GCN, WLASL": "oh-stgcn",
           "Ours: S-G, SupCon": "S-G", "Ours: S-G, InfoNCE": "S-G~infonce", "Ours: H-G separated, InfoNCE": "H-G^X~infonce"}
    fd = {k: F[v]["1+1-xs"]["mean"] for k, v in key.items()}
    fd["SignCLIP method"] = SC["fdmse"]["SignCLIP_noface"]["1+1-xs"]["mean"]
    order = lambda d: sorted(d, key=d.get, reverse=True)  # noqa: E731
    ours = [k for k in six if k.startswith("Ours")]
    out = {"six_target_order": order(six), "fdmse_order": order(fd),
           "ours_order_same": order({k: six[k] for k in ours}) == order({k: fd[k] for k in ours}),
           "full_order_same": order(six) == order(fd), "six": six, "fdmse": fd}
    print("ordering", json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    out = {"1": item1(), "2": item2(), "3": item3(), "4": item4()}
    json.dump(out, open(os.path.join(HERE, "v41_facts.json"), "w"), indent=1)

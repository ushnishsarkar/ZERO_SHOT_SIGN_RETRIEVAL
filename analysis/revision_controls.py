"""D11-D13: controls registered in ANALYSIS_PLAN.md before training (matched clipping, positives per anchor,
retrained part models).

    python analysis/revision_controls.py   ->  analysis/revision_controls.json

Endpoints: six-target 1+1-xs and whole-xs Hit@1 (analysis.load), seeds 0-2, paired by seed; intervals from the
crossed bootstrap of analysis.boot_ci. The fixed curvature (c = softplus(c_raw) = 1) is checked in every _C1 run.
D13 compares the retrained part models with the full S-G SupCon model and with its test-time removal
(occlusion.json, whole-xs only).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402

PROTOS = ("1+1-xs", "whole-xs")


def grid(tag, proto, seeds=A.SEEDS):
    rows = []
    for s in seeds:
        r = A.load(f"{tag}_s{s}")
        if r is None:
            raise FileNotFoundError(tag, s)
        rows.append([r[t][proto]["hit@1"] for t in A.TARGETS])
    return np.array(rows, float)


def occl_grid(part):
    return np.array([[json.load(open(os.path.join(A.RUNS, f"S-G_u0_s{s}", "occlusion.json")))[part][t]["hit@1"]
                      for t in A.TARGETS] for s in A.SEEDS], float)


def contrast(a, b, rng, ga=None, gb=None, protos=PROTOS):
    row = {"a": a, "b": b}
    for p in protos:
        x = grid(a, p) if ga is None else ga
        y = grid(b, p) if gb is None else gb
        d = x - y
        lo, hi = A.boot_ci(d, rng)
        row[p] = {"a": float(x.mean()), "b": float(y.mean()), "diff": float(d.mean()), "ci": [float(lo), float(hi)],
                  "targets_positive": int((d.mean(0) > 0).sum()), "excludes_0": bool(lo > 0 or hi < 0)}
    return row


def check_c1(tag):
    for s in A.SEEDS:
        sd = torch.load(os.path.join(A.RUNS, f"{tag}_s{s}", "best.pt"), map_location="cpu", weights_only=False)
        c = float(torch.nn.functional.softplus(sd.get("model", sd)["head.c_raw"]))
        assert abs(c - 1) < 1e-6, (tag, s, c)


def main():
    rng = np.random.default_rng(0)
    out = {}

    # D11
    d11 = []
    for cfg in ("H-G_u0_Linfonce", "H-P_u0_Linfonce", "H-T_u0_Linfonce", "H-G_u0_Linfonce_X"):
        c1 = cfg + "_C1"  # train.py puts _C1 after _X
        check_c1(c1)
        d11.append({"config": cfg, "H(c=1) - E": contrast(c1, "E" + cfg[1:], rng),
                    "H(learned) - H(c=1)": contrast(cfg, c1, rng), "H(learned) - E": contrast(cfg, "E" + cfg[1:], rng)})
    out["D11"] = d11

    # D12: K=4 is the existing grid (P=32)
    tags = {("supcon", 2): "S-G_u0_K2", ("supcon", 4): "S-G_u0", ("supcon", 8): "S-G_u0_K8",
            ("infonce", 4): "S-G_u0_Linfonce", ("infonce", 8): "S-G_u0_Linfonce_K8"}
    d12 = {"levels": {f"{l}/K{k}": {p: float(grid(t, p).mean()) for p in PROTOS} for (l, k), t in tags.items()},
           "gap_K4": contrast(tags["infonce", 4], tags["supcon", 4], rng),
           "gap_K8": contrast(tags["infonce", 8], tags["supcon", 8], rng),
           "supcon_K8 - K4": contrast(tags["supcon", 8], tags["supcon", 4], rng),
           "supcon_K2 - K4": contrast(tags["supcon", 2], tags["supcon", 4], rng),
           "infonce_K8 - K4": contrast(tags["infonce", 8], tags["infonce", 4], rng)}
    # gap(K8) - gap(K4), paired by seed
    for p in PROTOS:
        dd = (grid(tags["infonce", 8], p) - grid(tags["supcon", 8], p)) - (grid(tags["infonce", 4], p) - grid(tags["supcon", 4], p))
        lo, hi = A.boot_ci(dd, rng)
        d12.setdefault("gap_K8 - gap_K4", {})[p] = {"diff": float(dd.mean()), "ci": [float(lo), float(hi)]}
    a, b = A.load("S-G_u0_Linfonce_K2_s0"), A.load("S-G_u0_K2_s0")
    d12["identity_K2_s0"] = {p: {t: [a[t][p]["hit@1"], b[t][p]["hit@1"]] for t in A.TARGETS} for p in PROTOS}
    d12["identity_K2_s0_max_abs_diff"] = max(abs(x - y) for p in PROTOS for x, y in d12["identity_K2_s0"][p].values())
    g4, g8 = d12["gap_K4"]["1+1-xs"], d12["gap_K8"]["1+1-xs"]
    d12["rule_grows"] = bool(g8["diff"] > g4["diff"] > 0 and g8["excludes_0"])
    out["D12"] = d12

    # D13 (whole-xs primary; 1+1-xs for the retrained models only, test-time removal was scored on whole-xs)
    full = grid("S-G_u0", "whole-xs")
    d13 = {}
    for part, tag in (("no_hands", "S-G_u0_NOhands"), ("no_body", "S-G_u0_NObody")):
        rt, tt = grid(tag, "whole-xs"), occl_grid(part)
        assert np.allclose(occl_grid("full"), full), "occlusion.json full != results whole-xs"
        d13[part] = {"retrained - test-time removal": contrast(tag, "occl", rng, rt, tt, ("whole-xs",)),
                     "retrained - full": contrast(tag, "S-G_u0", rng, rt, full, ("whole-xs",)),
                     "test-time removal - full": contrast("occl", "S-G_u0", rng, tt, full, ("whole-xs",)),
                     "retrained - full (1+1-xs)": contrast(tag, "S-G_u0", rng, protos=("1+1-xs",)),
                     "per_target_whole-xs": {t: {"full": float(full[:, j].mean()), "test-time": float(tt[:, j].mean()),
                                                 "retrained": float(rt[:, j].mean())} for j, t in enumerate(A.TARGETS)},
                     "per_seed_mean_whole-xs": {"full": full.mean(1).tolist(), "test-time": tt.mean(1).tolist(),
                                                "retrained": rt.mean(1).tolist()}}
    out["D13"] = d13
    json.dump(out, open(os.path.join(HERE, "revision_controls.json"), "w"), indent=1)

    def show(name, r):
        print(f"  {name:28s}", "  ".join(f"{p}: {r[p]['a']:.2f} vs {r[p]['b']:.2f}  {r[p]['diff']:+.2f} "
                                         f"[{r[p]['ci'][0]:+.2f}, {r[p]['ci'][1]:+.2f}] {r[p]['targets_positive']}/6"
                                         for p in PROTOS if p in r))
    print("D11")
    for r in d11:
        print(r["config"])
        for k in ("H(c=1) - E", "H(learned) - H(c=1)", "H(learned) - E"):
            show(k, r[k])
    print("D12 levels", json.dumps({k: {p: round(v, 2) for p, v in x.items()} for k, x in d12["levels"].items()}))
    for k in ("gap_K4", "gap_K8", "supcon_K8 - K4", "supcon_K2 - K4", "infonce_K8 - K4"):
        show(k, d12[k])
    print("  gap_K8 - gap_K4", d12["gap_K8 - gap_K4"])
    print("  K2 identity max |diff|", d12["identity_K2_s0_max_abs_diff"], "rule_grows", d12["rule_grows"])
    print("D13")
    for part, r in d13.items():
        print(part)
        for k, v in r.items():
            if isinstance(v, dict) and "a" in v:
                show(k, v)
        print("  ", {t: {k: round(x, 1) for k, x in v.items()} for t, v in r["per_target_whole-xs"].items()})


if __name__ == "__main__":
    main()

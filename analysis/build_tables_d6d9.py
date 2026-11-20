"""Tables for plan deviations D6-D9 (post hoc) ->
analysis/tables_d6d9.json.

Absolute values come from the runs via analysis.grid (seeds 0-2 unless
stated); test rows come from analysis/analysis_d6d8.json and
analysis/analysis_d9.json, so this script never recomputes a statistic.
Cells whose runs are not finished are written as "pending".

    python analysis/analysis_d6d8.py && python analysis/build_tables_d6d9.py
"""
import json
import os

import numpy as np

import analysis as A
import analysis_d6d8  # noqa: F401  (registers the ^X run names and the OpenHands references)

HERE = os.path.dirname(os.path.abspath(__file__))
AN = json.load(open(os.path.join(HERE, "analysis_d6d8.json")))
D9 = json.load(open(os.path.join(HERE, "analysis_d9.json")))
GEOS = {"S": "Spherical", "E": "Euclidean", "H": "Hyperbolic"}
AGGS = {"G": "Global", "P": "Part (product)", "F": "Part (barycentre)", "T": "Part (token attn.)"}
PEND = "pending"


def seed_mean(arm, proto, seeds=(0, 1, 2)):
    """six-target mean Hit@1 per seed -> 'mean ± SD' (single value for deterministic references)"""
    old = A.SEEDS
    A.SEEDS = tuple(seeds)
    try:
        g = A.grid(arm, proto, "hit@1", 1.0)
    finally:
        A.SEEDS = old
    if g is None:
        return PEND
    m = g.mean(1)
    return f"{m.mean():.1f}" if np.ptp(m) == 0 else f"{m.mean():.1f} ± {m.std(ddof=1):.1f}"


def per_target(arm, proto):
    g = A.grid(arm, proto, "hit@1", 1.0)
    return [PEND] * 7 if g is None else [f"{v:.1f}" for v in g.mean(0)] + [f"{g.mean():.1f}"]


def f2(x):
    return ("+" if x >= 0 else "−") + f"{abs(x):.2f}"


def ci(c):
    return f"[{f2(c[0])}, {f2(c[1])}]"


def p3(p):
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def test_row(r, label=None):
    """one contrast row: Contrast, Δ, CI, Holm p, targets better, claim (+ LMM if present)"""
    name = label or f"{r['a']} vs {r['b']}".replace("^X", "^{X}").replace("~infonce", " (InfoNCE)").replace("~ce", " (CE)")
    if r.get("status") != "done":
        return [name, "", "", "", "", PEND]
    c = r.get("ci") or r.get("ci_t")
    claim = r.get("claim", "a > b" if r["p_holm"] < 0.05 and c[0] > 0 else "b > a" if r["p_holm"] < 0.05 and c[1] < 0
                  else "–")
    claim = {"a > b": "first better", "b > a": "second better", "not robust": "no claim"}.get(claim, claim)
    row = [name, f2(r["mean_diff"]), ci(c), p3(r["p_holm"]), f"{r['datasets_positive']}/6", claim]
    if "lmm" in r:
        l = r["lmm"]
        row.append(f"{f2(l['est'])} ± {l['se']:.2f}, p = {p3(l['p'])}" if "est" in l else "fit failed")
    return row


T = {}
# ---- D8: learned cross-lingual baselines (absolute, per target)
T["d8_abs"] = []
for proto, plab in (("1+1-xs", "1+1"), ("4+1-xs", "4+1")):
    for arm, lab in (("S-G", "Ours, S-G (SupCon)"), ("S-G~infonce", "Ours, S-G (InfoNCE)"),
                     ("S-G^X", "Ours, S-G^{X} (SupCon)"), ("oh-slgcn", "OpenHands SL-GCN (WLASL)"),
                     ("oh-stgcn", "OpenHands ST-GCN (WLASL)")):
        T["d8_abs"].append([plab, lab] + per_target(arm, proto))
T["d8_tests"] = [[r.get("protocol", ""), *test_row(r)] for k in ("D8/transfer_learned", "D8/transfer_learned_infonce")
                 for r in AN[k]["rows"]]
T["d8_du"] = [[r0.get("protocol", ""), *test_row(r)] for r0, r in
              zip(AN["D8/transfer_learned"]["rows"], AN["D8/transfer_learned_datasetunit"]["rows"])]

# ---- D9: cross-entropy control
T["d9_abs"] = [[GEOS[g], lab] + [seed_mean(f"{g}-G{suf}", p) for p in ("whole-xs", "1+1-xs")]
               for g in "SE" for suf, lab in (("~ce", "Cross-entropy"), ("", "SupCon"), ("~infonce", "InfoNCE"))]
T["d9_tests"] = [test_row(r) for r in D9["rows"]]

# ---- D6: part-separated encoder (absolute, both losses)
T["d6_abs"] = []
for loss, suf in (("SupCon", ""), ("InfoNCE", "~infonce")):
    for a in AGGS:
        for g in GEOS:
            arm = f"{g}-{a}"
            T["d6_abs"].append([loss, GEOS[g], AGGS[a]] + [seed_mean(arm + x + suf, p) for p in ("whole-xs", "1+1-xs")
                                                           for x in ("", "^X")])
T["d6_tests"] = {}
for fam in ("F6c_sep_vs_joint", "F6b_part_vs_global", "F6a_geometry"):
    for loss in ("supcon", "infonce"):
        T["d6_tests"][f"{fam}/{loss}"] = [test_row(r) for r in AN[f"D6/{fam}/{loss}/primary"]["rows"]]

# ---- D7: eight seeds, dataset as the unit + LMM
T["d7_tests"] = {f"{loss}": [test_row(r) for r in AN[f"D7/geometry/{loss}/primary"]["rows"]]
                 for loss in ("supcon", "infonce")}
T["d7_tests"]["loss"] = [test_row(r) for r in AN["D7/loss_infonce/primary"]["rows"]]
T["d7_abs"] = [[GEOS[g], AGGS[a], seed_mean(f"{g}-{a}", "whole-xs", range(8)),
                seed_mean(f"{g}-{a}~infonce", "whole-xs", range(8))] for a in AGGS for g in GEOS]


def family(rows):
    """a family's Holm correction is only final when every contrast in it is evaluable"""
    return rows if all(r[-1] != PEND for r in rows) else [r[:1] + [""] * (len(r) - 2) + [PEND] for r in rows]


for k in T["d6_tests"]:
    T["d6_tests"][k] = family(T["d6_tests"][k])
for k in T["d7_tests"]:
    T["d7_tests"][k] = family(T["d7_tests"][k])


def count(rows):
    done = [r for r in rows if r[-1] != PEND and len(r) > 5]
    return len(done), sum(r[5] in ("first better", "second better") for r in done)


T["summary"] = {k: count(v) for k, v in [*T["d6_tests"].items(), *(("D7/" + k, v) for k, v in T["d7_tests"].items())]}
json.dump(T, open(os.path.join(HERE, "tables_d6d9.json"), "w"), indent=1, ensure_ascii=False)
for k, v in T["summary"].items():
    print(f"{k:32} evaluable {v[0]:2}  claims {v[1]}")

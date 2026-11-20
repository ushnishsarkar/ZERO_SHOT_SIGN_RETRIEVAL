"""Post hoc sensitivity analyses. Not part of the
pre-specified plan; reported as such.

    python analysis/sensitivity_review.py   # writes analysis/sensitivity_review.json

S1 (M6)  the same families on the four signer-controlled targets only
         (AUTSL, Slovo, INCLUDE, LSA64; WLPSL and SSL have no signer IDs).
S2 (M4)  dataset as the unit: one-sample t-test on the 6 per-target means
         (seeds averaged), so the shared seed effect is not counted 6 times.
S3 (M5)  geometry and loss families on the few-shot endpoint (1+1-xs Hit@1).
S4 (M3)  one Holm correction across every primary-endpoint contrast in
         analysis/analysis.json (paper-level family-wise error).
"""
import json
import os

import numpy as np
from scipy.stats import ttest_1samp

import analysis as A

HERE = os.path.dirname(os.path.abspath(__file__))
SIGNER_CONTROLLED = ["autsl", "slovo", "include", "lsa64"]
GEO_INFONCE = [(f"{a}~infonce", f"{b}~infonce") for a, b in A.GEOMETRY]


def family(pairs, proto, metric="hit@1", scale=1.0, targets=None):
    """analysis.contrast_family on a target subset; claim needs all-but-one targets in the right direction"""
    full = A.TARGETS
    A.TARGETS = targets or full
    try:
        res = A.contrast_family(pairs, proto, metric, scale)
    finally:
        A.TARGETS = full
    n = len(targets or full)
    for r in res["rows"]:
        if r["status"] != "done":
            continue
        k = r["datasets_positive"]
        r["claim"] = ("a > b" if r["p_holm"] < 0.05 and r["ci"][0] > 0 and k >= n - 1 else
                      "b > a" if r["p_holm"] < 0.05 and r["ci"][1] < 0 and k <= 1 else
                      "no practical difference" if -A.PRACTICAL < r["ci"][0] and r["ci"][1] < A.PRACTICAL else
                      "inconclusive")
    return res


def dataset_unit(pairs, proto, metric="hit@1", scale=1.0):
    rows = []
    for a, b, *pr in pairs:
        ga, gb = A.grid(a, pr[0] if pr else proto, metric, scale), A.grid(b, pr[0] if pr else proto, metric, scale)
        if ga is None or gb is None:
            rows.append({"a": a, "b": b, "status": "pending"})
            continue
        m = (ga - gb).mean(0)  # per-target mean over seeds
        t = ttest_1samp(m, 0.0)
        ci = t.confidence_interval(0.95)
        rows.append({"a": a, "b": b, "status": "done", "mean_diff": float(m.mean()), "ci_t": [float(ci.low), float(ci.high)],
                     "p": float(t.pvalue), "datasets_positive": int((m > 0).sum())})
    done = [r for r in rows if r["status"] == "done"]
    for r, q in zip(done, A.holm(np.array([r["p"] for r in done]))):
        r["p_holm"] = float(q)
    return {"rows": rows}


def global_holm():
    an = json.load(open(os.path.join(HERE, "analysis.json")))
    items = [(fam, r) for fam, res in an.items() if fam.endswith("/primary")
             for r in res["rows"] if r.get("status") == "done" and "p" in r]
    adj = A.holm(np.array([r["p"] for _, r in items]))
    out = []
    for (fam, r), q in zip(items, adj):
        keeps = (r["claim"] in ("a > b", "b > a")) and q < 0.05
        out.append({"family": fam, "a": r["a"], "b": r["b"], "protocol": r.get("protocol"), "claim_family": r["claim"],
                    "p": r["p"], "p_holm_family": r["p_holm"], "p_holm_global": float(q),
                    "claim_survives_global": bool(keeps) if r["claim"] in ("a > b", "b > a") else None})
    return {"n_tests": len(items), "rows": out}


if __name__ == "__main__":
    wx = "whole-xs"
    out = {
        "S1_transfer_4targets": family(A.TRANSFER, None, targets=SIGNER_CONTROLLED),
        "S1_geometry_4targets": family(A.GEOMETRY, wx, targets=SIGNER_CONTROLLED),
        "S1_geometry_infonce_4targets": family(GEO_INFONCE, wx, targets=SIGNER_CONTROLLED),
        "S1_loss_4targets": family(A.LOSS, wx, targets=SIGNER_CONTROLLED),
        "S2_transfer_datasetunit": dataset_unit(A.TRANSFER, None),
        "S2_geometry_datasetunit": dataset_unit(A.GEOMETRY, wx),
        "S2_geometry_infonce_datasetunit": dataset_unit(GEO_INFONCE, wx),
        "S2_loss_datasetunit": dataset_unit(A.LOSS, wx),
        "S2_tau_best_datasetunit": dataset_unit([("S-G~infonce%0.1", "S-G%0.05")], wx),
        "S3_geometry_1shot": family(A.GEOMETRY, "1+1-xs"),
        "S3_geometry_infonce_1shot": family(GEO_INFONCE, "1+1-xs"),
        "S3_loss_1shot": family(A.LOSS, "1+1-xs"),
        "S3_geometry_1shot_4targets": family(A.GEOMETRY, "1+1-xs", targets=SIGNER_CONTROLLED),
        "S4_global_holm": global_holm(),
    }
    json.dump(out, open(os.path.join(HERE, "sensitivity_review.json"), "w"), indent=1)
    for k, v in out.items():
        print(f"\n## {k}" + (f" ({v['n_tests']} tests)" if "n_tests" in v else ""))
        for r in v["rows"]:
            if r.get("status", "done") != "done":
                print("  pending", r["a"], r["b"]); continue
            if k.startswith("S4"):
                if r["claim_survives_global"] is not None:
                    print(f"  {r['family']:<28} {r['a']} vs {r['b']} {r['protocol'] or ''}: fam {r['p_holm_family']:.3g} "
                          f"global {r['p_holm_global']:.3g} -> {'kept' if r['claim_survives_global'] else 'LOST'}")
            elif "ci_t" in r:
                print(f"  {r['a']} vs {r['b']}: Δ {r['mean_diff']:+.2f} t-CI [{r['ci_t'][0]:+.2f}, {r['ci_t'][1]:+.2f}] "
                      f"p={r['p']:.3g} holm={r['p_holm']:.3g} +{r['datasets_positive']}/6")
            else:
                print(f"  {r['a']} vs {r['b']} [{r['protocol']}]: Δ {r['mean_diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] "
                      f"holm={r['p_holm']:.3g} +{r['datasets_positive']} -> {r['claim']}")

"""Sensitivity checks S1-S3 for the separated-vs-joint contrasts (F6c), and one
Holm correction (S4) over every primary-endpoint contrast of analysis.json and
analysis_d6d8.json (D6 families and D8; D7 uses its own dataset-unit rule and
is excluded). Post hoc, same functions as sensitivity_review.py.

    python analysis/sensitivity_sep.py    # writes analysis/sensitivity_sep.json
"""
import json
import os

import numpy as np

import analysis as A
import analysis_d6d8  # noqa: F401  (patches A.run_name for "^X" arms)
from sensitivity_review import SIGNER_CONTROLLED, dataset_unit, family

HERE = os.path.dirname(os.path.abspath(__file__))


def sep_pairs(loss):
    suf = f"~{loss}" if loss else ""
    return [(f"{a}^X{suf}", f"{a}{suf}") for a in A.LOSS_ARMS]


def global_holm_all():
    items = []
    for fn in ("analysis.json", "analysis_d6d8.json"):
        for fam, res in json.load(open(os.path.join(HERE, fn))).items():
            if fam.startswith("D7/") or not (fam.endswith("/primary") or fam.startswith("D8/transfer_learned")):
                continue
            if fam.endswith("datasetunit"):
                continue
            items += [(fam, r) for r in res["rows"] if r.get("status") == "done" and "p" in r and "claim" in r]
    adj = A.holm(np.array([r["p"] for _, r in items]))
    out = []
    for (fam, r), q in zip(items, adj):
        claimed = r["claim"] in ("a > b", "b > a")
        out.append({"family": fam, "a": r["a"], "b": r["b"], "protocol": r.get("protocol"), "claim_family": r["claim"],
                    "mean_diff": r["mean_diff"], "p": r["p"], "p_holm_global": float(q),
                    "claim_survives_global": bool(claimed and q < 0.05) if claimed else None})
    return {"n_tests": len(items), "rows": out}


if __name__ == "__main__":
    wx = "whole-xs"
    out = {}
    for loss in (None, "infonce"):
        tag = "supcon" if loss is None else loss
        out[f"S1_sep_{tag}_4targets"] = family(sep_pairs(loss), wx, targets=SIGNER_CONTROLLED)
        out[f"S2_sep_{tag}_datasetunit"] = dataset_unit(sep_pairs(loss), wx)
        out[f"S3_sep_{tag}_1shot"] = family(sep_pairs(loss), "1+1-xs")
    out["S4_global_holm_all"] = global_holm_all()
    json.dump(out, open(os.path.join(HERE, "sensitivity_sep.json"), "w"), indent=1)
    for k, v in out.items():
        if k.startswith("S4"):
            kept = sum(r["claim_survives_global"] is True for r in v["rows"])
            lost = sum(r["claim_survives_global"] is False for r in v["rows"])
            print(f"## {k}: {v['n_tests']} tests, claims kept {kept}, lost {lost}")
            continue
        print(f"## {k}")
        for r in v["rows"]:
            if r["status"] != "done":
                print("  pending", r["a"], r["b"]); continue
            print(f"  {r['a']} vs {r['b']}: Δ {r['mean_diff']:+.2f} holm={r['p_holm']:.3g} +{r['datasets_positive']} "
                  f"-> {r.get('claim', 'sig' if r['p_holm'] < 0.05 else 'ns')}")

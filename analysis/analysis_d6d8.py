"""Analyses for plan deviations D6-D8 (the analysis plan), written before
their results existed. Uses analysis.py unchanged (its globals are swapped
only inside try/finally).

    python analysis/analysis_d6d8.py      # writes analysis/analysis_d6d8.json

D6  part-separated encoder ("^X" arms = runs with suffix _X): F6a geometry,
    F6b part vs global, F6c separated vs joint; SupCon primary, InfoNCE
    secondary; Hit@1 primary, MAP@R co-primary; original rule, seeds 0-2.
D7  seeds 0-7: primary = dataset-unit t-test (claim: Holm < .05, t-CI
    excludes 0, >= 5/6 targets); secondary = original rule on 48 pairs;
    descriptive linear mixed model (random seed and dataset intercepts).
D8  OpenHands WLASL SL-GCN / ST-GCN vs S-G (and S-G InfoNCE), 1+1 and 4+1.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import analysis as A
from sensitivity_review import dataset_unit

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_RUN_NAME = A.run_name


def run_name(arm, seed, **kw):
    """'H-F^X' -> the part-separated run of H-F (suffix _X before the seed)."""
    if arm.endswith("^X"):
        name = ORIG_RUN_NAME(arm[:-2], seed, **kw)
        return name[: name.rindex("_s")] + "_X" + name[name.rindex("_s"):]
    return ORIG_RUN_NAME(arm, seed, **kw)


A.run_name = run_name
A.REFERENCES.update({"oh-slgcn": "baseline_openhands-slgcn", "oh-stgcn": "baseline_openhands-stgcn"})


def with_seeds(seeds, fn, *args, **kw):
    old = A.SEEDS
    A.SEEDS = tuple(seeds)
    try:
        return fn(*args, **kw)
    finally:
        A.SEEDS = old


def x(pairs, loss=None):
    """map (a, b) arm pairs to part-separated arms (and a loss suffix)."""
    suf = f"~{loss}" if loss else ""
    return [(f"{a}^X{suf}", f"{b}^X{suf}") for a, b in pairs]


def lossed(pairs, loss=None):
    suf = f"~{loss}" if loss else ""
    return [(f"{a}{suf}", f"{b}{suf}") for a, b in pairs]


def d7_primary(pairs, proto, metric, scale):
    res = with_seeds(range(8), dataset_unit, pairs, proto, metric, scale)
    for r in res["rows"]:
        if r["status"] != "done":
            continue
        k = r["datasets_positive"]
        r["claim"] = ("a > b" if r["p_holm"] < 0.05 and r["ci_t"][0] > 0 and k >= 5 else
                      "b > a" if r["p_holm"] < 0.05 and r["ci_t"][1] < 0 and k <= 1 else "not robust")
        ga, gb = with_seeds(range(8), A.grid, r["a"], proto, metric, scale), with_seeds(range(8), A.grid, r["b"], proto, metric, scale)
        d = ga - gb
        df = pd.DataFrame([(d[i, j], i, j) for i in range(d.shape[0]) for j in range(d.shape[1])], columns=["d", "seed", "data"])
        df["g"] = 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.mixedlm("d ~ 1", df, groups="g", vc_formula={"seed": "0 + C(seed)", "data": "0 + C(data)"}).fit(reml=True)
            r["lmm"] = {"est": float(fit.params["Intercept"]), "se": float(fit.bse["Intercept"]), "p": float(fit.pvalues["Intercept"])}
        except Exception as e:  # reported, not hidden
            r["lmm"] = {"error": str(e)[:200]}
    return res


if __name__ == "__main__":
    out = {}
    for ename, (proto, metric, scale) in A.ENDPOINTS.items():
        for loss in (None, "infonce"):
            tag = f"{'supcon' if loss is None else loss}/{ename}"
            out[f"D6/F6a_geometry/{tag}"] = A.contrast_family(x(A.GEOMETRY, loss), proto, metric, scale)
            out[f"D6/F6b_part_vs_global/{tag}"] = A.contrast_family(x(A.PART, loss), proto, metric, scale)
            sep_vs_joint = [(f"{a}^X" + (f"~{loss}" if loss else ""), a + (f"~{loss}" if loss else "")) for a in A.LOSS_ARMS]
            out[f"D6/F6c_sep_vs_joint/{tag}"] = A.contrast_family(sep_vs_joint, proto, metric, scale)
            out[f"D7/geometry/{tag}"] = d7_primary(lossed(A.GEOMETRY, loss), proto, metric, scale)
            out[f"D7/geometry_48pairs/{tag}"] = with_seeds(range(8), A.contrast_family, lossed(A.GEOMETRY, loss), proto, metric, scale)
        out[f"D7/loss_infonce/{ename}"] = d7_primary([(f"{a}~infonce", a) for a in A.LOSS_ARMS], proto, metric, scale)
    d8 = [(a, ref, pr) for pr in ("1+1-xs", "4+1-xs") for ref in ("oh-slgcn", "oh-stgcn") for a in ("S-G",)]
    out["D8/transfer_learned"] = A.contrast_family(d8, None, "hit@1", 1.0)
    out["D8/transfer_learned_infonce"] = A.contrast_family([("S-G~infonce", r, p) for _, r, p in d8], None, "hit@1", 1.0)
    out["D8/transfer_learned_datasetunit"] = dataset_unit(d8, None)
    json.dump(out, open(os.path.join(HERE, "analysis_d6d8.json"), "w"), indent=1)
    for fam, res in out.items():
        rows = res["rows"]
        n_done = sum(r.get("status") == "done" for r in rows)
        print(f"\n## {fam}: {n_done}/{len(rows)} evaluable")
        for r in rows:
            if r.get("status") != "done":
                continue
            ci = r.get("ci") or r.get("ci_t")
            lmm = r.get("lmm", {})
            print(f"  {r['a']} vs {r['b']} {r.get('protocol') or ''}: Δ {r['mean_diff']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] "
                  f"holm={r['p_holm']:.3g} +{r['datasets_positive']} -> {r.get('claim', '')}"
                  + (f"  LMM {lmm['est']:+.2f}±{lmm['se']:.2f} p={lmm['p']:.3g}" if "est" in lmm else ""))

"""D17: reporting checks for manuscript v3 (no training). See ANALYSIS_PLAN.md D17.

    python analysis/v3_facts.py   ->  analysis/v3_facts.json
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402
from headline_ci import grid  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "runs")
S3, S8 = (0, 1, 2), tuple(range(8))
DET = ("baseline_dtw-isa", "baseline_openhands-slgcn")


def g(tag, seeds, proto):
    if tag in DET:
        return grid(tag, seeds, proto)
    rows = []
    for s in seeds:
        r = A.load(f"{tag}_s{s}")
        assert r is not None, (tag, s)
        rows.append([r[t][proto]["hit@1"] for t in A.TARGETS])
    return np.array(rows, float)


def t_ci(d):
    """dataset-unit t-interval: mean over seeds per target, then t over the 6 targets"""
    m = d.mean(0)
    n = len(m)
    h = stats.t.ppf(0.975, n - 1) * m.std(ddof=1) / np.sqrt(n)
    return float(m.mean()), [float(m.mean() - h), float(m.mean() + h)]


CONTRASTS = [
    ("reference - angle DTW", "S-G_u0", "baseline_dtw-isa", S3),
    ("reference - OpenHands SL-GCN", "S-G_u0", "baseline_openhands-slgcn", S3),
    ("reference - SignCLIP method", "S-G_u0", "SignCLIP_noface", S3),
    ("InfoNCE - SupCon (S-G, 8 seeds)", "S-G_u0_Linfonce", "S-G_u0", S8),
    ("InfoNCE + separated - reference", "S-G_u0_Linfonce_X", "S-G_u0", S3),
    ("best - reference", "H-G_u0_Linfonce_X", "S-G_u0", S3),
]


def tcis():
    rng = np.random.default_rng(0)
    out = []
    for name, a, b, seeds in CONTRASTS:
        row = {"contrast": name}
        for proto in ("1+1-xs", "whole-xs"):
            if "dtw" in b and proto == "whole-xs":
                continue
            d = g(a, seeds, proto) - g(b, seeds, proto)
            est, ci = t_ci(d)
            row[proto] = {"diff": est, "t_ci": ci, "boot_ci": [float(x) for x in A.boot_ci(d, rng)]}
        out.append(row)
    return out


def d7():
    d = json.load(open(os.path.join(HERE, "analysis_d6d8.json")))
    out = {}
    for k, v in d.items():
        if not k.startswith("D7/") or "48pairs" in k:
            continue
        rows = v["rows"]
        out[k] = {"n": len(rows),
                  "robust": [(r["a"], r["b"], r["claim"], round(r["p_holm"], 4)) for r in rows
                             if r["claim"] in ("a > b", "b > a")],
                  "ht": [(r["a"], r["b"], r["claim"], round(r["p_holm"], 4)) for r in rows if r["a"].startswith("H-T")]}
    return out


def last(f):
    rows = [json.loads(x) for x in open(f) if x.strip()]
    return rows[-1]


def clipping():
    out = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "[EH]-[GPFT]_u0*_s[0-9]", "history.jsonl"))):
        tag = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]
        if "_C1" in tag or "_R" in tag or "_K" in tag or "_D" in tag or "_T" in tag or "_F" in tag[4:] or "_m" in tag:
            continue
        v = last(f).get("clipped")
        if v is not None:
            out.setdefault(tag, []).append(float(v))
    return {k: {"mean": float(np.mean(v)), "n": len(v)} for k, v in out.items()}


def vdd():
    out = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*_s[0-9]", "oneshot_vdd.json"))):
        tag = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]
        out.setdefault(tag, []).append(json.load(open(f))["recall@1"])
    return {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
            for k, v in out.items()}


def ce_check():
    out = {}
    for s in S3:
        h = last(os.path.join(RUNS, f"E-G_u0_Lce_s{s}", "history.jsonl"))
        a, b = A.load(f"E-G_u0_Lce_s{s}"), A.load(f"S-G_u0_Lce_s{s}")
        dif = [abs(a[t]["whole-xs"]["hit@1"] - b[t]["whole-xs"]["hit@1"]) for t in A.TARGETS]
        out[s] = {"scale": h["scale"], "clipped": h["clipped"], "max_abs_target_diff_whole": max(dif)}
    return out


if __name__ == "__main__":
    res = {"t_intervals": tcis(), "d7": d7(), "clipping": clipping(), "vdd": vdd(), "ce_check": ce_check()}
    json.dump(res, open(os.path.join(HERE, "v3_facts.json"), "w"), indent=1)
    for r in res["t_intervals"]:
        print(r)
    for k, v in res["d7"].items():
        print(k, v)
    print({k: round(v["mean"], 3) for k, v in res["clipping"].items() if v["mean"] > 0.01})
    print(res["vdd"])
    print(res["ce_check"])

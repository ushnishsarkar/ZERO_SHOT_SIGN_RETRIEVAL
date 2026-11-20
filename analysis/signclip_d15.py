"""D15: SignCLIP's method retrained on our ASL-Citizen keypoints without face mesh, registered in ANALYSIS_PLAN.md
before training.

    python analysis/signclip_d15.py   ->  analysis/signclip_d15.json

Fidelity: ASL-Citizen test video-to-text R@1/5/10 from fairseq's RetrievalPredictor (the second of the two printed
lines; metric.py prints t2v, then v2t). Endpoints: six-target 1+1-xs and whole-xs Hit@1 (analysis.load), seeds 0-2,
paired by seed; intervals from the crossed bootstrap of analysis.boot_ci. CISLR and FDMSE-ISL300 are descriptive.
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402
from revision_controls import contrast, grid  # noqa: E402

SC, REF, BEST = "SignCLIP_noface", "S-G_u0", "H-G_u0_Linfonce_X"
PROTOS = ("1+1-xs", "whole-xs")


def fidelity(s):
    log = open(os.path.join(A.RUNS, f"{SC}_s{s}", f"test_s{s}.log")).read()
    lines = [ln for ln in log.splitlines() if ln.startswith("R@1:")]
    assert len(lines) == 2 and "P@1" in lines[0] and "P@1" not in lines[1], lines  # t2v, then v2t
    return {k: float(v) for k, v in re.findall(r"(R@\d+): ([\d.]+)", lines[1])}


def per_seed(fn):
    v = np.array([fn(s) for s in A.SEEDS], float)
    return {"per_seed": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}


def fdmse(tag, proto):
    return per_seed(lambda s: json.load(open(os.path.join(A.RUNS, f"{tag}_s{s}", "results_fdmse.json")))
                    ["fdmse"][proto]["hit@1"])


def cislr(tag):
    if tag == SC:
        return per_seed(lambda s: json.load(open(os.path.join(A.RUNS, f"{SC}_s{s}", "results_cislr.json")))["hit@1"])
    pr = json.load(open(os.path.join(HERE, "dictionary_eval_cislr.json")))["per_run"]
    return per_seed(lambda s: pr[f"{tag}_s{s}"]["hit@1"])


def main():
    rng = np.random.default_rng(0)
    out = {"fidelity_v2t": {s: fidelity(s) for s in A.SEEDS}}
    out["fidelity_v2t"]["mean"] = {k: float(np.mean([out["fidelity_v2t"][s][k] for s in A.SEEDS]))
                                   for k in ("R@1", "R@5", "R@10")}
    out["six_target"] = {tag: {p: {"mean": float(grid(tag, p).mean()),
                                   "per_target": dict(zip(A.TARGETS, grid(tag, p).mean(0).round(2).tolist()))}
                               for p in PROTOS} for tag in (SC, REF, BEST)}
    out["contrasts"] = [contrast(SC, REF, rng), contrast(SC, BEST, rng)]
    out["asl_test_whole_xs"] = {tag: per_seed(lambda s, t=tag: A.load(f"{t}_s{s}")["asl_test"]["whole-xs"]["hit@1"])
                                for tag in (SC, REF, BEST)}
    out["fdmse"] = {tag: {p: fdmse(tag, p) for p in PROTOS} for tag in (SC, REF, BEST)}
    out["cislr_hit1"] = {tag: cislr(tag) for tag in (SC, REF, BEST)}
    json.dump(out, open(os.path.join(HERE, "signclip_d15.json"), "w"), indent=1)

    f = out["fidelity_v2t"]["mean"]
    print(f"fidelity v2t R@1 {f['R@1']:.3f} R@5 {f['R@5']:.3f} R@10 {f['R@10']:.3f}")
    for tag in (SC, REF, BEST):
        print(f"{tag:20s}", "  ".join(f"{p} {out['six_target'][tag][p]['mean']:.2f}" for p in PROTOS),
              f" asl {out['asl_test_whole_xs'][tag]['mean']:.2f}",
              "  fdmse " + " ".join(f"{out['fdmse'][tag][p]['mean']:.2f}" for p in PROTOS),
              f"  cislr {out['cislr_hit1'][tag]['mean']:.2f}")
        print(" " * 21, out["six_target"][tag]["1+1-xs"]["per_target"])
    for c in out["contrasts"]:
        for p in PROTOS:
            r = c[p]
            print(f"{c['a']} - {c['b']} {p}: {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"
                  f" targets>0 {r['targets_positive']}/6")


if __name__ == "__main__":
    main()

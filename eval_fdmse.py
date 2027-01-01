"""Score frozen encoders and the reference methods on FDMSE-ISL300 (seventh target).

    python eval_fdmse.py --runs runs/S-G_u0_s0 ...        # trained / untrained checkpoints
    python eval_fdmse.py --all                             # every non-smoke run with best.pt
    python eval_fdmse.py --references                      # raw keypoints, OpenHands SL-GCN / ST-GCN

Same model loading as evaluate.py's __main__ (clip length from the run config) and the same
evaluate() call, restricted to the population "fdmse". Results go to <run>/results_fdmse.json and
<run>/eval_fdmse/; existing results files of the six-target study are never written. A run whose
results_fdmse.json exists is skipped. The DTW references are scored by
dtw_baseline.py --populations fdmse (it adds the population to its own results.json).
"""
import argparse
import glob
import json
import os
import time

import torch

import data as _data
from data import Bank
from evaluate import evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
POP = ["fdmse"]


def load_run(run):
    from model import RetrievalModel
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    _data.T_OUT = cfg.get("frames", 64)
    proxies = ck["model"].get("head.proxies")
    model = RetrievalModel(cfg["arm"], alpha=cfg.get("alpha", 0.7), part_sep=cfg.get("part_sep", False),
                           late_joint_last=cfg.get("late_joint_last", False),
                           backbone=cfg.get("backbone", "transformer"), feat_drop=cfg.get("feat_drop", "none"),
                           init_c=cfg["init_c"], margin=cfg.get("margin", 0.0), loss=cfg.get("loss", "supcon"),
                           n_classes=(proxies.shape[0] if proxies is not None else ck["model"]["head.classifier.weight"].shape[0]
                                      if "head.classifier.weight" in ck["model"] else 0),
                           dim=cfg.get("dim", 128)).cuda()
    model.load_state_dict(ck["model"])
    return model, ck["epoch"]


def score(run, model, epoch, banks, trials, save_emb=True):
    out = os.path.join(run, "results_fdmse.json")
    t0 = time.time()
    with torch.no_grad():
        res = evaluate(model.eval(), banks, "cuda", POP, n_trials=trials,
                       save_dir=os.path.join(run, "eval_fdmse"), save_emb=save_emb)
    res["best_epoch"] = epoch
    json.dump(res, open(out, "w"), indent=1)
    print(f"{os.path.basename(run)}: {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--references", action="store_true")
    ap.add_argument("--trials", type=int, default=100)
    a = ap.parse_args()
    banks = {"fdmse": Bank("fdmse")}
    runs = list(a.runs)
    if a.all:
        for f in sorted(glob.glob(os.path.join(HERE, "runs", "*", "best.pt"))):
            run = os.path.dirname(f)
            cfg = os.path.join(run, "config.json")
            if os.path.exists(cfg) and json.load(open(cfg)).get("smoke"):
                continue
            runs.append(run)
    for run in runs:
        if os.path.exists(os.path.join(run, "results_fdmse.json")):
            continue
        model, epoch = load_run(run)
        score(run, model, epoch, banks, a.trials)
    if a.references:
        from baseline_raw import RawBaseline
        from baseline_openhands import OpenHandsBaseline
        _data.T_OUT = 64
        refs = [("baseline_raw-all", lambda: RawBaseline("all"), False),
                ("baseline_raw-hands", lambda: RawBaseline("hands"), False),
                ("baseline_openhands-slgcn", lambda: OpenHandsBaseline("slgcn"), True),
                ("baseline_openhands-stgcn", lambda: OpenHandsBaseline("stgcn"), True)]
        for name, make, emb in refs:
            run = os.path.join(HERE, "runs", name)
            if os.path.exists(os.path.join(run, "results_fdmse.json")):
                continue
            score(run, make().cuda(), -1, banks, a.trials, save_emb=emb)


if __name__ == "__main__":
    main()

"""Test-time part occlusion: how much does each trained model rely on the body,
the left hand and the right hand?

    python occlusion.py --runs runs/H-P_u0_s0 runs/E-P_u0_s0 ...

For each condition the chosen parts are removed from every clip at test time
(all feature channels zeroed and the part mask set to absent, exactly as when
MediaPipe misses the part), and whole-population cross-signer retrieval is
re-scored on every population. Writes <run>/occlusion.json.
"""
import argparse
import json
import os

import torch
import torch.nn as nn

from data import PARTS, Bank
from evaluate import DEFAULT_POPULATIONS, POPULATIONS, Population, run_protocol
from model import RetrievalModel

CONDITIONS = {"full": [], "no_hands": ["left", "right"], "no_body": ["body"],
              "no_left": ["left"], "no_right": ["right"]}
PART_IDX = {p: i for i, p in enumerate(PARTS)}


class Occluded(nn.Module):
    """Wraps a model; removes the given parts from the input."""

    def __init__(self, model, parts):
        super().__init__()
        self.model, self.parts, self.head = model, parts, model.head

    def forward(self, x, masks):
        x, masks = x.clone(), masks.clone()
        for p in self.parts:
            x[:, :, PARTS[p]] = 0
            masks[:, :, PART_IDX[p]] = False
        return self.model(x, masks)


def load_model(run):
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    import data
    data.T_OUT = cfg.get("frames", 64)  # clip-length ablation runs store their length
    proxies = ck["model"].get("head.proxies")
    m = RetrievalModel(cfg["arm"], alpha=cfg.get("alpha", 0.7), part_sep=cfg.get("part_sep", False),
                       late_joint_last=cfg.get("late_joint_last", False),
                       backbone=cfg.get("backbone", "transformer"), feat_drop=cfg.get("feat_drop", "none"), init_c=cfg["init_c"],
                       margin=cfg.get("margin", 0.0), loss=cfg.get("loss", "supcon"),
                       n_classes=(proxies.shape[0] if proxies is not None else ck["model"]["head.classifier.weight"].shape[0]
                                  if "head.classifier.weight" in ck["model"] else 0), dim=cfg.get("dim", 128), clip_r=cfg.get("clip_r", 2.3))
    m.load_state_dict(ck["model"])
    return m.cuda().eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    banks = {n: Bank(n) for n in {POPULATIONS[p][0] for p in DEFAULT_POPULATIONS}}
    for run in a.runs:
        out_f = os.path.join(run, "occlusion.json")
        if os.path.exists(out_f):
            print("skip", run)
            continue
        model = load_model(run)
        res = {}
        for cond, parts in CONDITIONS.items():
            wrapped = Occluded(model, parts).eval()
            res[cond] = {}
            for name in DEFAULT_POPULATIONS:
                pop = Population(banks[POPULATIONS[name][0]], name).embed(wrapped, "cuda")
                r, _ = run_protocol(wrapped, pop, "whole-xs", 0)
                res[cond][name] = {k: r[k] for k in ("hit@1", "hit@5", "map", "map@r", "n_queries")}
            print(run, cond, {n: round(v["hit@1"], 1) for n, v in res[cond].items()}, flush=True)
        json.dump(res, open(out_f, "w"), indent=1)

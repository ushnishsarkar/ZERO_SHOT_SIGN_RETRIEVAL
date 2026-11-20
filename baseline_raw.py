"""Learning-free retrieval baselines on the same preprocessed input.

    python baseline_raw.py --kind all     # normalised x, y of all 55 landmarks
    python baseline_raw.py --kind hands   # wrist-relative x, y of both hands

Each clip is the flattened [64 frames x landmarks x 2] vector (missing
landmarks are zero), L2-normalised and compared by cosine similarity, under
exactly the protocols, trials and populations of evaluate.py. Writes
runs/baseline_raw-<kind>/results.json.
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import Bank
from evaluate import DEFAULT_POPULATIONS, POPULATIONS, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
# feature channels: 0-1 normalised x, y; 2-3 part-relative x, y; 4-5 velocity; 6 valid
KINDS = {"all": (slice(0, 55), slice(0, 2)), "hands": (slice(0, 42), slice(2, 4))}


class Cosine(nn.Module):
    def similarity(self, q, g):
        return q[:, 0] @ g[:, 0].T


class RawBaseline(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.joints, self.channels = KINDS[kind]
        self.head = Cosine()

    def forward(self, x, masks):
        return F.normalize(x[:, :, self.joints, self.channels].flatten(1).float(), dim=-1)[:, None]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(KINDS), required=True)
    ap.add_argument("--trials", type=int, default=100)
    a = ap.parse_args()
    run = os.path.join(HERE, "runs", f"baseline_raw-{a.kind}")
    os.makedirs(run, exist_ok=True)
    banks = {n: Bank(n) for n in {POPULATIONS[p][0] for p in DEFAULT_POPULATIONS}}
    res = evaluate(RawBaseline(a.kind).cuda(), banks, "cuda", n_trials=a.trials,
                   save_dir=os.path.join(run, "eval"), save_emb=False)  # raw vectors are ~1 GB
    res["best_epoch"] = -1
    json.dump(res, open(os.path.join(run, "results.json"), "w"), indent=1)

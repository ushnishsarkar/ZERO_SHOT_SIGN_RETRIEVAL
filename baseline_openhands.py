"""Learned cross-lingual baselines (plan deviation D8): OpenHands pose encoders
trained on WLASL2000 (ASL), used frozen as clip embedders.

    python baseline_openhands.py --model slgcn    # SL-GCN (decoupled GCN)
    python baseline_openhands.py --model stgcn    # ST-GCN

Input follows the OpenHands WLASL configs: the 27 MediaPipe Holistic points of
the `mediapipe_holistic_minimal_27` preset (nose, eyes, shoulders, elbows and
10 points per hand), x, y only, centred and scaled at clip level by the
shoulders (CenterAndScaleNormalize, frame_level=False). The points are taken
from our cache (already shoulder-normalised, missing joints zero, 64 frames),
so the only differences from OpenHands' own pipeline are the 64-frame
resampling and zero-filled missing joints. The 256-d encoder output (global
average pool, before the WLASL classifier) is L2-normalised and compared by
cosine similarity under exactly the protocols, trials and populations of
evaluate.py. Writes runs/baseline_openhands-<model>/results.json.

Code: third_party/openhands (Apache-2.0, unmodified). Weights: OpenHands release
checkpoints_v1 (wlasl_slgcn.zip, wlasl_stgcn.zip), converted to plain state
dicts in third_party/openhands_ckpt (loaded with weights_only=True).
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from data import Bank
from evaluate import DEFAULT_POPULATIONS, POPULATIONS, evaluate
from third_party.openhands.decoupled_gcn import DecoupledGCN
from third_party.openhands.st_gcn import STGCN

HERE = os.path.dirname(os.path.abspath(__file__))
CK = os.path.join(HERE, "third_party", "openhands_ckpt")
# our joints: 0-20 left hand, 21-41 right hand, 42-54 body = MediaPipe pose [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
# OpenHands minimal_27 = pose [0, 2, 5, 11, 12, 13, 14] + left hand [0, 4, 5, 8, 9, 12, 13, 16, 17, 20] + right hand (same)
HAND = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]
IDX27 = [42, 43, 44, 49, 50, 51, 52] + HAND + [21 + i for i in HAND]
SHOULDERS = (3, 4)  # shoulder_mediapipe_holistic_minimal_27
MODELS = {"slgcn": (DecoupledGCN, "wlasl_slgcn"), "stgcn": (STGCN, "wlasl_stgcn")}


class Cosine(nn.Module):
    def similarity(self, q, g):
        return q[:, 0] @ g[:, 0].T


def center_and_scale(x):
    """OpenHands CenterAndScaleNormalize at clip level; x [B, T, V, 2]."""
    p1, p2 = x[:, :, SHOULDERS[0]], x[:, :, SHOULDERS[1]]       # [B, T, 2]
    center = ((p1 + p2) / 2).mean(1)                              # [B, 2]
    dist = ((p1 - p2) ** 2).sum(-1).sqrt().mean(1)                # [B]
    scale = 1.0 / dist
    ok = torch.isfinite(scale)                                    # OpenHands: do not normalise if inf
    center = torch.where(ok[:, None], center, torch.zeros_like(center))
    scale = torch.where(ok, scale, torch.ones_like(scale))
    return (x - center[:, None, None]) * scale[:, None, None, None]


class OpenHandsBaseline(nn.Module):
    def __init__(self, name):
        super().__init__()
        cls, ck = MODELS[name]
        cfg = OmegaConf.load(os.path.join(CK, f"{ck}_config.yaml"))
        self.encoder = cls(in_channels=2, **cfg.model.encoder.params)
        sd = torch.load(os.path.join(CK, f"{ck}.pt"), map_location="cpu", weights_only=True)
        enc = {k[len("model.encoder."):]: v for k, v in sd.items() if k.startswith("model.encoder.")}
        self.encoder.load_state_dict(enc, strict=True)
        self.head = Cosine()

    def forward(self, x, masks):
        p = x[:, :, IDX27, 0:2].float()                           # [B, T, 27, 2]
        p = center_and_scale(p).permute(0, 3, 1, 2).contiguous()  # [B, 2, T, 27]
        return F.normalize(self.encoder(p), dim=-1)[:, None]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--trials", type=int, default=100)
    a = ap.parse_args()
    run = os.path.join(HERE, "runs", f"baseline_openhands-{a.model}")
    os.makedirs(run, exist_ok=True)
    banks = {n: Bank(n) for n in {POPULATIONS[p][0] for p in DEFAULT_POPULATIONS}}
    model = OpenHandsBaseline(a.model).cuda().eval()
    with torch.no_grad():
        res = evaluate(model, banks, "cuda", n_trials=a.trials, save_dir=os.path.join(run, "eval"))
    res["best_epoch"] = -1
    json.dump(res, open(os.path.join(run, "results.json"), "w"), indent=1)

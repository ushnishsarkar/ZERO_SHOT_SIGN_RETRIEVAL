"""Diagnostic for the hyperbolic barycentre + ProxyNCA++ failure (H-F~proxynca).

Question: does it fail to fit the ASL training clips, or fit them and not
generalise to the (signer-disjoint) validation split? For each model, on a
fixed random subset of training clips (same size as val) and on val:
whole-population cross-signer Hit@1 and proxy classification accuracy.
Uses best.pt, eval mode (no augmentation). Writes runs/diag_proxy_hf.json.

    python diag_proxy_hf.py
"""
import json
import os

import numpy as np
import torch

from data import Bank
from evaluate import Population, run_protocol
from model import RetrievalModel
import geometry as geo

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = ["H-F_u0_Lproxynca_s0", "H-G_u0_Lproxynca_s0", "H-P_u0_Lproxynca_s0", "S-F_u0_Lproxynca_s0", "H-F_u0_s0"]


class Subset(Population):
    """A Population over given bank indices (training clips)."""

    def __init__(self, bank, ids):
        self.name = "asl_train_subset"
        self.ids = list(ids)
        meta = [bank.meta[i] for i in self.ids]
        codes = {lab: k for k, lab in enumerate(sorted({m["label"] for m in meta}))}
        self.lab = np.array([codes[m["label"]] for m in meta])
        scodes = {s: k for k, s in enumerate(sorted({m["signer"] for m in meta}))}
        self.sig = np.array([scodes[m["signer"]] for m in meta])
        self.split = np.array([m["split"] for m in meta])
        self.uids = [m["uid"] for m in meta]
        self.bank, self.emb = bank, None


def main():
    device = "cuda"
    asl = Bank("asl")
    train_all = sorted({m["label"] for m in asl.meta if m["split"] == "train"})
    gloss_code = {g: k for k, g in enumerate(train_all)}  # same order as train.py's lab_codes
    val = Population(asl, "asl_val")
    tr_ids = asl.select("train")
    sub = np.random.default_rng(0).choice(len(tr_ids), len(val.ids), replace=False)
    train = Subset(asl, [tr_ids[i] for i in sorted(sub)])
    out = {}
    for run in RUNS:
        ck = torch.load(os.path.join(HERE, "runs", run, "best.pt"), map_location="cpu", weights_only=False)
        cfg = ck["config"]
        cfg = {"alpha": 0.7, "init_c": 1.0, "margin": 0.0, "loss": "supcon", "dim": 128, "init_tau": 0.1, **cfg}  # train.py defaults
        model = RetrievalModel(cfg["arm"], alpha=cfg["alpha"], init_c=cfg["init_c"], margin=cfg["margin"],
                               loss=cfg["loss"], n_classes=len(gloss_code), dim=cfg["dim"],
                               init_tau=cfg["init_tau"]).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        rec = {"best_epoch": ck["epoch"]}
        with torch.no_grad():
            for name, pop in (("train", train), ("val", val)):
                pop.embed(model, device)
                rec[f"{name}_hit@1"] = run_protocol(model, pop, "whole-xs", 0)[0]["hit@1"]
                emb, h = pop.emb, model.head
                if h.geometry == "hyp":
                    r = geo.dist0(emb, h.curv())  # [N, slots]
                    rec[f"{name}_radius_median"] = float(r.median())
                if cfg["loss"] == "proxynca":
                    y = torch.tensor([gloss_code[pop.bank.meta[i]["label"]] for i in pop.ids], device=device)
                    pts = h.proxy_points()
                    pred = torch.cat([h.similarity(emb[k:k + 512], pts).argmax(1) for k in range(0, len(emb), 512)])
                    rec[f"{name}_proxy_acc"] = float((pred == y).float().mean() * 100)
                    if h.geometry == "hyp":
                        rec["proxy_radius_median"] = float(geo.dist0(pts, h.curv()).median())
        out[run] = rec
        print(run, {k: round(v, 2) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
    json.dump(out, open(os.path.join(HERE, "runs", "diag_proxy_hf.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

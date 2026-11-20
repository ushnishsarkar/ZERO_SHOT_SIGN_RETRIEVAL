"""D22: our frozen models on the Slovo episodes of Lanza (2026). See ANALYSIS_PLAN.md D22.

    python analysis/d22_lanza_slovo.py   ->  analysis/d22.json      (CPU, saved embeddings only)
"""
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KP = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
from metrics import retrieve  # noqa: E402
from model import RetrievalModel  # noqa: E402
from prep import DATASETS  # noqa: E402

from paths import LANZA  # noqa: E402  (a clone of the release of Lanza, 2026)
SEEDS = (0, 1, 2)
CFG = {"reference, ASL-Citizen": "S-G_u0", "reference, AUTSL": "S-G_u0_SRCautsl",
       "best, ASL-Citizen": "H-G_u0_Linfonce_X", "best, AUTSL": "H-G_u0_Linfonce_X_SRCautsl"}
LANZA_PUBLISHED = 18.2  # standard donor, proto, k = 1, mean of 4 donors x 5 draws (v41_facts item 3)


def load_head(run):
    ck = torch.load(os.path.join(ROOT, "runs", run, "best.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    proxies = ck["model"].get("head.proxies")
    model = RetrievalModel(cfg["arm"], alpha=cfg.get("alpha", 0.7), part_sep=cfg.get("part_sep", False),
                           init_c=cfg["init_c"], margin=cfg.get("margin", 0.0), loss=cfg.get("loss", "supcon"),
                           n_classes=(proxies.shape[0] if proxies is not None else ck["model"]["head.classifier.weight"].shape[0]
                                      if "head.classifier.weight" in ck["model"] else 0),
                           dim=cfg.get("dim", 128))
    model.load_state_dict(ck["model"])
    return model.eval()


def saved(run, target="slovo"):
    d = os.path.join(ROOT, "runs", run, "eval_v2" if os.path.exists(os.path.join(ROOT, "runs", run, "results_v2.json"))
                     else "eval")
    res = json.load(open(os.path.join(ROOT, "runs", run, "results_v2.json" if d.endswith("v2") else "results.json")))
    idx = json.load(open(os.path.join(d, f"{target}_index.json")))
    return torch.from_numpy(np.load(os.path.join(d, f"{target}_emb.npy"))), idx, res


def hit1(model, emb, lab, q, g, sig=None):
    excl = None
    if sig is not None:
        qt, gt, st = torch.as_tensor(q), torch.as_tensor(g), torch.as_tensor(sig)

        def excl(i, dev):
            qi = qt[torch.as_tensor(i)]
            return (qi[:, None] == gt[None, :]) | (st[qi][:, None] == st[gt][None, :])
    with torch.no_grad():
        r = retrieve(model.head.similarity, emb[q], emb[g], lab[q], lab[g], excl)
    v = r["valid"]
    return 100 * float(r["hit@1"][v].mean()), int((~v).sum())


if __name__ == "__main__":
    folder = DATASETS["slovo"] if os.path.isabs(DATASETS["slovo"]) else os.path.join(KP, DATASETS["slovo"])
    vid2uid = {e["video_id"]: e["uid"] for e in json.load(open(os.path.join(folder, "index.json")))["videos"]}
    rows = list(csv.DictReader(open(os.path.join(LANZA, "staging", "slovo_subset120.csv"))))
    split = json.load(open(os.path.join(LANZA, "splits", "slovo.json")))
    assert split["n_clips"] == len(rows) == 2400 and all(r["attachment_id"] in vid2uid for r in rows)
    trials = np.load(os.path.join(ROOT, "cache", "trials", "slovo_1+1-xs_n100_seed0.npz"))
    import glob
    lz = [r["accuracy"] for f in glob.glob(os.path.join(LANZA, "paper_results", "cells", "s[0-3]_standard_rawrecipients.json"))
          for r in json.load(open(f)) if r["k"] == 1 and r["method"] == "proto" and r["target"] == "slovo"]
    assert len(lz) == 20 and abs(np.mean(lz) - LANZA_PUBLISHED) < 0.05
    out = {"episodes": [], "systems": {}, "check": {}, "lanza_published": LANZA_PUBLISHED,
           "lanza_published_sd": float(np.std(lz, ddof=1)), "lanza_n": len(lz)}
    for e in split["episodes"]:
        k1, ts, vs = e["k1"], set(e["test_signers"]), set(e["val_signers"])
        assert all(rows[i]["user_id"] in ts for i in k1["test"])
        assert all(rows[i]["user_id"] not in ts | vs for i in k1["support"])
        assert len({rows[i]["text"] for i in k1["support"]}) == len(k1["support"]) == k1["n_classes"]
        out["episodes"].append({"eval_seed": e["eval_seed"], "classes": k1["n_classes"], "test": len(k1["test"])})
    for name, tag in CFG.items():
        acc = []
        for s in SEEDS:
            run = f"{tag}_s{s}"
            model = load_head(run)
            emb, idx, res = saved(run)
            pos = {u: k for k, u in enumerate(idx["uids"])}
            lab, sig = np.array(idx["labels"]), np.array(idx["signers"])
            # pipeline check: our own Slovo 1+1-xs from the same saved embeddings and trials
            mine = np.mean([hit1(model, emb, lab, trials[f"q{t}"], trials[f"g{t}"], sig)[0] for t in range(100)])
            ref = res["slovo"]["1+1-xs"]["hit@1"]
            assert abs(mine - ref) < 0.05, (run, mine, ref)
            out["check"][run] = [round(float(mine), 3), ref]
            for e in split["episodes"]:
                q = np.array([pos[vid2uid[rows[i]["attachment_id"]]] for i in e["k1"]["test"]])
                g = np.array([pos[vid2uid[rows[i]["attachment_id"]]] for i in e["k1"]["support"]])
                a, bad = hit1(model, emb, lab, q, g)
                assert bad == 0
                acc.append(a)
            print(run, "check", round(float(mine), 3), ref, "episodes", np.round(acc[-5:], 1), flush=True)
        out["systems"][name] = {"mean": float(np.mean(acc)), "min": float(min(acc)), "max": float(max(acc)),
                                "per_seed": [float(np.mean(acc[5 * i:5 * i + 5])) for i in range(len(SEEDS))],
                                "values": acc}
    json.dump(out, open(os.path.join(HERE, "d22.json"), "w"), indent=1)
    for k, v in out["systems"].items():
        print(f"{k:24s} {v['mean']:5.1f}  [{v['min']:.1f}-{v['max']:.1f}]  per seed {np.round(v['per_seed'], 1)}")
    print("Lanza published", LANZA_PUBLISHED)

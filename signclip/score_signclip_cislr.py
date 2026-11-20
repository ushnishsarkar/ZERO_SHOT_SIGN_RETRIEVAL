"""D15: CISLR dictionary search for the retrained SignCLIP models, as paper/cislr_errors.py does for our encoders.

    python signclip/score_signclip_cislr.py   ->  runs/SignCLIP_noface_s{seed}/results_cislr.json (seeds with embeddings)

Queries and gallery entries are the clips eval_dictionary.read_dir keeps (the set behind dictionary_eval_cislr.json),
matched by uid; words from prototype.csv / test.csv; cosine similarity; metrics.retrieve_gloss.
"""
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from eval_dictionary import read_dir  # noqa: E402
from metrics import retrieve_gloss  # noqa: E402

from paths import CISLR  # noqa: E402
C = CISLR


def table(name):
    with open(os.path.join(C, name), newline="") as f:
        return {r["uid"]: r["gloss"].strip().lower() for r in csv.DictReader(f)}


def cos(q, g):
    return q @ g.T


def main():
    proto, test = table("prototype.csv"), table("test.csv")
    G = read_dir(os.path.join(C, "eval", "gallery_npz"))
    Q = read_dir(os.path.join(C, "eval", "queries_npz"))
    vid = lambda c: os.path.splitext(os.path.basename(c[3]))[0]  # noqa: E731
    words = sorted(set(proto.values()))
    code = {w: i for i, w in enumerate(words)}
    g_lab = np.array([code[proto[vid(c)]] for c in G])
    q_lab = np.array([code[test[vid(c)]] for c in Q])
    for s in (0, 1, 2):
        d = os.path.join(ROOT, "runs", f"SignCLIP_noface_s{s}", "emb")
        if not os.path.exists(os.path.join(d, "cislr_queries_emb.npy")):
            continue
        out = {}
        embs = []
        for part, clips in (("gallery", G), ("queries", Q)):
            E = np.load(os.path.join(d, f"cislr_{part}_emb.npy"))
            row = {u: i for i, u in enumerate(json.load(open(os.path.join(d, f"cislr_{part}_uids.json"))))}
            e = torch.as_tensor(E[[row[c[4]] for c in clips]], device="cuda")
            embs.append(e / e.norm(dim=1, keepdim=True))
        r = retrieve_gloss(cos, embs[1], embs[0], q_lab, g_lab)
        assert r["valid"].all()
        rank = np.rint(1 / np.asarray(r["rr"])).astype(int)
        for k in (1, 5, 10):
            out[f"hit@{k}"] = float((rank <= k).mean() * 100)
        out["mrr"] = float(np.mean(1 / rank))
        out["n_queries"], out["n_gallery"] = len(Q), len(G)
        json.dump(out, open(os.path.join(ROOT, "runs", f"SignCLIP_noface_s{s}", "results_cislr.json"), "w"), indent=1)
        print(s, out, flush=True)


if __name__ == "__main__":
    main()

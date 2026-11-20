"""AUTSL reverse-dictionary protocol of Orazumbekov et al. (2026, Sign-Lang@LREC, Sec. 3):
a 226-sign subset "with four training videos per label and one test video per label",
the four training videos forming the gallery and the test video the query. The paper
does not publish its sample, so we redraw it 100 times with fixed seeds (shared by every
model). AUTSL train and test signers are disjoint, so queries never share a signer with
their gallery. Metrics as in the paper: Recall@1/5/10 (= Hit@k) and mAP over the four
relevant gallery clips.

    python eval_autsl_oraz.py --runs runs/S-G_u0_s0 ...
Writes <run>/autsl_oraz.json (mean ± SD over draws).
"""
import argparse
import json
import os

import numpy as np
import torch

import evaluate as ev
from data import Bank
from metrics import retrieve
from occlusion import load_model

N_DRAWS = 100
K_GALLERY = 4


def draws(pop, n_draws=N_DRAWS):
    tr = {}
    te = {}
    for k in np.flatnonzero(pop.split == "train"):
        tr.setdefault(pop.lab[k], []).append(k)
    for k in np.flatnonzero(pop.split == "test"):
        te.setdefault(pop.lab[k], []).append(k)
    signs = sorted(set(tr) & set(te))
    out = []
    for s in range(n_draws):
        rng = np.random.default_rng(1000 + s)
        g = np.concatenate([rng.choice(tr[c], K_GALLERY, replace=False) for c in signs])
        q = np.array([rng.choice(te[c]) for c in signs])
        out.append((q, g))
    return signs, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    pop = ev.Population(Bank("autsl"), "autsl")
    signs, dr = draws(pop)
    assert len(signs) == 226, len(signs)
    for run in a.runs:
        if os.path.basename(run).startswith("baseline_openhands"):  # frozen OpenHands encoders: cosine on stored embeddings
            sim = lambda x, y: x[:, 0] @ y[:, 0].T
        else:
            sim = load_model(run).head.similarity
        d = next(os.path.join(run, e) for e in ("eval_v2", "eval")
                 if os.path.exists(os.path.join(run, e, "autsl_emb.npy")))
        emb = np.load(os.path.join(d, "autsl_emb.npy"))
        assert json.load(open(os.path.join(d, "autsl_index.json")))["uids"] == pop.uids
        E = torch.as_tensor(emb, device="cuda")
        res = {k: [] for k in ("hit@1", "hit@5", "hit@10", "ap")}
        with torch.no_grad():
            for q, g in dr:
                r = retrieve(sim, E[q], E[g], pop.lab[q], pop.lab[g])
                assert r["valid"].all()
                for k in res:
                    res[k].append(float(r[k].mean()) * (100 if k.startswith("hit") else 1))
        out = {k: float(np.mean(v)) for k, v in res.items()}
        out.update({k + "_sd": float(np.std(v, ddof=1)) for k, v in res.items()})
        out.update(n_queries=len(signs), n_gallery=len(signs) * K_GALLERY, n_draws=N_DRAWS)
        json.dump(out, open(os.path.join(run, "autsl_oraz.json"), "w"), indent=1)
        print(run, {k: round(v, 3) for k, v in out.items() if not k.endswith("_sd")}, flush=True)

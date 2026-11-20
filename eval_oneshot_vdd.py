"""AUTSL one-shot protocol of Vandendriessche et al. (2025, arXiv:2502.20171, Sec. 3.2):
all AUTSL test clips are queries; the support set is one random training clip per
sign, redrawn 100 times with fixed seeds (shared by every model). AUTSL train and
test signers are disjoint, so no further signer filtering is applied.

    python eval_oneshot_vdd.py --runs runs/S-G_u0_s0 ...
Writes <run>/oneshot_vdd.json (Recall@1 = Hit@1 and MRR, mean ± SD over draws).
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


def supports(pop, n_draws=N_DRAWS):
    train = np.flatnonzero(pop.split == "train")
    by_class = {}
    for k in train:
        by_class.setdefault(pop.lab[k], []).append(k)
    out = []
    for s in range(n_draws):
        rng = np.random.default_rng(s)
        out.append(np.array(sorted(rng.choice(m) for c, m in sorted(by_class.items()))))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    pop = ev.Population(Bank("autsl"), "autsl")
    q = np.flatnonzero(pop.split == "test")
    sups = supports(pop)
    assert all(len(g) == len(set(pop.lab)) for g in sups)
    for run in a.runs:
        model = load_model(run)
        d = next(os.path.join(run, e) for e in ("eval_v2", "eval")  # rescored runs keep eval_v2
                 if os.path.exists(os.path.join(run, e, "autsl_emb.npy")))
        emb = np.load(os.path.join(d, "autsl_emb.npy"))
        idx = json.load(open(os.path.join(d, "autsl_index.json")))
        assert idx["uids"] == pop.uids
        E = torch.as_tensor(emb, device="cuda")
        h1, mrr = [], []
        with torch.no_grad():
            for g in sups:
                r = retrieve(model.head.similarity, E[q], E[g], pop.lab[q], pop.lab[g])
                h1.append(100 * r["hit@1"][r["valid"]].mean())
                mrr.append(r["rr"][r["valid"]].mean())
        res = {"recall@1": float(np.mean(h1)), "recall@1_sd": float(np.std(h1, ddof=1)),
               "mrr": float(np.mean(mrr)), "mrr_sd": float(np.std(mrr, ddof=1)), "n_queries": int(len(q))}
        json.dump(res, open(os.path.join(run, "oneshot_vdd.json"), "w"), indent=1)
        print(run, {k: round(v, 3) for k, v in res.items()}, flush=True)

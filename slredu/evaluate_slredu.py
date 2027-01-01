"""Frozen encoders on SL-ReDu isolated GSL (21 signers, 369 signs, 7,549 queries, seven official signer-independent folds).

    python slredu/evaluate_slredu.py [--data data/slredu] [--models H-G LF4 Joint-H] [--seeds 0 1 2] [--out slredu/new_results]

Full galleries: every query against all training clips of its fold (18,204 to 18,770). Small galleries: 100 draws per fold
(draws.npz) of one or four references per sign (369 or 1,476 clips), the same for every model and seed. Similarity is the
model's own; distances are computed on the CPU in float32 and exact ties go to the earlier clip of the official list.

Writes <out>/full/by_signer_seed.csv, <out>/sparse/by_signer_seed.csv and <out>/sparse/by_draw_cells.csv.gz (counts and sums
per signer or draw). Then: python slredu/aggregate_full.py --dir <out>/full; python slredu/aggregate_sparse.py --dir <out>/sparse
(both need all three models and seeds).
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
import torch

from common import CORRUPT, DATA, DRAWS, HERE, REPO, RUNS, folds, sign, signer
import data as D
import evaluate as ev
from model import RetrievalModel


def load(run):
    ck = torch.load(os.path.join(REPO, "runs", run, "best.pt"), map_location="cpu", weights_only=False)
    c = ck["config"]
    D.T_OUT = c.get("frames", 64)
    m = RetrievalModel(c["arm"], part_sep=c.get("part_sep", False), late_joint_last=c.get("late_joint_last", False),
                       backbone=c.get("backbone", "transformer"), feat_drop=c.get("feat_drop", "none"),
                       init_c=c["init_c"], loss=c.get("loss", "supcon"), dim=c.get("dim", 128), clip_r=c.get("clip_r", 2.3))
    m.load_state_dict(ck["model"])
    return m.eval()


def positive_ranks(dist, lab, ql, k):
    """1-based ranks of the k references of each query's sign, and the number of distinct signs down to the first of them."""
    order = torch.sort(dist, dim=1, stable=True).indices
    S = lab[order]
    r = (S == ql[:, None]).nonzero()[:, 1].view(len(ql), k) + 1 if k else (S == ql[:, None]).int().argmax(1, keepdim=True) + 1
    pos = torch.arange(1, S.shape[1] + 1, device=S.device).expand_as(S)
    first = torch.full((len(ql), 369), S.shape[1] + 1, device=S.device).scatter_reduce_(1, S, pos, "amin")
    return r.cpu().numpy(), (first <= r[:, :1]).sum(1).cpu().numpy()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--cache", default=None, help="default: <data>/cache")
    ap.add_argument("--models", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=os.path.join(HERE, "new_results"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D.CACHE = a.cache or os.path.join(a.data, "cache")
    bank, F, z = D.Bank("gsl"), folds(a.data), np.load(os.path.join(HERE, "draws.npz"))
    row = {m["uid"]: i for i, m in enumerate(bank.meta)}
    code = {int(s): k for k, s in enumerate(z["sign_ids"])}
    full, cells, draw_cells = [], [], []
    for name in a.models:
        for s in a.seeds:
            model = load(f"{RUNS[name]}_s{s}").to(dev)
            E, head = ev.embed(model, bank, range(len(bank.meta)), dev).float().cpu(), model.head.float().cpu()
            for f, (tr, te) in F.items():
                keep = [i for i, v in enumerate(tr) if v not in CORRUPT]
                col = np.full(len(tr), -1)
                col[keep] = np.arange(len(keep))
                Eq, Eg = E[[row[v] for v in te]], E[[row[tr[i]] for i in keep]]
                dist = torch.cat([-head.similarity(Eq[i:i + 256], Eg) for i in range(0, len(te), 256)]).to(dev)
                lab = torch.tensor([code[sign(tr[i])] for i in keep], device=dev)
                ql, sig = torch.tensor([code[sign(v)] for v in te], device=dev), np.array([signer(v) for v in te])
                v, g = positive_ranks(dist, lab, ql, 0)
                v = v[:, 0]
                for x in np.unique(sig):
                    i = sig == x
                    full.append([name, s, f, x, int(i.sum()), *(int((v[i] <= k).sum()) for k in (1, 5, 10)),
                                 *(int((g[i] <= k).sum()) for k in (5, 10))])
                refs, qs = z[f"fold{f}_reference_rows"], z[f"fold{f}_query_rows"]
                for K in (1, 4):
                    base, Q = dict(model=name, seed=s, references=K), []
                    for d in range(DRAWS):
                        c = torch.from_numpy(np.sort(col[refs[d, :, :K]].ravel())).to(dev)
                        r, g = positive_ranks(dist[:, c], lab[c], ql, K)
                        first = r[:, 0]
                        Q.append(np.stack([first <= 1, first <= 5, first <= 10, 1 / first, (np.arange(1, K + 1) / r).mean(1),
                                           g <= 5, g <= 10], 1).astype(np.float64))
                    Q, dd = np.stack(Q), np.arange(DRAWS)[:, None]                     # [draw, query, metric]
                    M = ("hit1", "hit5", "hit10", "rr", "ap", "gloss5", "gloss10")
                    one = Q[dd, qs]                                                    # [draw, sign, metric]
                    for x in np.unique(sig):
                        i, sel = np.flatnonzero(sig == x), sig[qs] == x
                        cells.append(dict(protocol="all_queries", **base, fold=f, signer_code=x, n=len(i) * DRAWS,
                                          **dict(zip(M, Q[:, i].sum((0, 1))))))
                        cells.append(dict(protocol="one_query_per_sign", **base, fold=f, signer_code=x, n=int(sel.sum()),
                                          **dict(zip(M, one[sel].sum(0)))))
                        draw_cells += [dict(protocol="all_queries", **base, draw=d, fold=f, signer_code=x, n=len(i),
                                            **dict(zip(M, Q[d, i].sum(0)))) for d in range(DRAWS)]
                    draw_cells += [dict(protocol="one_query_per_sign", **base, draw=d, fold=f, signer_code=0, n=369,
                                        **dict(zip(M, one[d].sum(0)))) for d in range(DRAWS)]
            print("done", name, s, flush=True)
    for p in ("full", "sparse"):
        os.makedirs(os.path.join(a.out, p), exist_ok=True)
    with open(os.path.join(a.out, "full", "by_signer_seed.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "seed", "fold", "signer_code", "n_queries", "hit1_count", "v5_count", "v10_count", "g5_count", "g10_count"])
        w.writerows(full)
    pd.DataFrame(cells).to_csv(os.path.join(a.out, "sparse", "by_signer_seed.csv"), index=False, float_format="%.12f")
    pd.DataFrame(draw_cells).to_csv(os.path.join(a.out, "sparse", "by_draw_cells.csv.gz"), index=False, float_format="%.12f")
    print("written", a.out)


if __name__ == "__main__":
    main()

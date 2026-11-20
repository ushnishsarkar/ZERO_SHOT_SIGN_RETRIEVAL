"""D14 / A2: effective vocabulary of each target and protocol, from the saved trials and the metadata only.

    python analysis/effective_gallery.py   ->  analysis/effective_gallery.json

For every query, the candidates are the trial gallery minus the query clip and, for -xs protocols, minus every clip of
the query's signer (exactly the exclusion in evaluate.Population.run). Reported per target and protocol:
listed classes, eligible classes (those supplying a query in a trial), query coverage, and per-query candidate
classes and gallery clips (mean / min / max over queries and trials).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from data import Bank  # noqa: E402
from evaluate import POPULATIONS, TRIAL_PROTOCOLS, Population  # noqa: E402

TARGETS = ("autsl", "slovo", "include", "lsa64", "wlpsl", "ssl")
N_TRIALS = 100


def per_query(pop, q, g, xs):
    """Candidate classes and clips for each query q[i] against gallery g."""
    lab_g, sig_g = pop.lab[g], pop.sig[g]
    ncls, nclip = [], []
    for qi in q:
        keep = g != qi
        if xs:
            keep &= sig_g != pop.sig[qi]
        ncls.append(len(np.unique(lab_g[keep])))
        nclip.append(int(keep.sum()))
    return ncls, nclip


def stats(v):
    v = np.asarray(v)
    return {"mean": float(v.mean()), "min": int(v.min()), "max": int(v.max())}


def main():
    out = {}
    for name in TARGETS:
        pop = Population(Bank(POPULATIONS[name][0]), name)
        n_listed = len(np.unique(pop.lab))
        every = np.arange(len(pop.ids))
        r = {"clips": len(every), "listed_classes": n_listed}
        for xs in (False, True):
            c, k = per_query(pop, every, every, xs)
            r["whole" + ("-xs" if xs else "")] = {"eligible_classes": n_listed, "queries": len(every),
                                                   "candidate_classes": stats(c), "gallery_clips": stats(k)}
        for base, (n_gallery, n_way) in TRIAL_PROTOCOLS.items():
            for xs in (False, True):
                proto = base + ("-xs" if xs else "")
                trials = pop.trials(n_gallery, xs, N_TRIALS, n_way=n_way)  # loads the saved file
                C, K, nq = [], [], []
                for q, g in trials:
                    c, k = per_query(pop, q, g, xs)
                    C += c
                    K += k
                    nq.append(len(q))
                r[proto] = {"queries_per_trial": stats(nq), "coverage_of_listed": float(np.mean(nq) / n_listed),
                            "candidate_classes": stats(C), "gallery_clips": stats(K)}
        out[name] = r
        print(name, n_listed, {p: round(v["candidate_classes"]["mean"], 1) for p, v in r.items()
                               if isinstance(v, dict)}, flush=True)
    json.dump(out, open(os.path.join(HERE, "effective_gallery.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

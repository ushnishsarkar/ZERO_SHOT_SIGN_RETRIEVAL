"""D25: SSL one-shot vs four-shot enrolment on the same signs, queries and distractor signs (no training).

    python analysis/d25_ssl_matched.py   ->  analysis/d25.json

Protocol (the analysis plan, D25): V = SSL glosses with >= 5 clips. Per trial and gloss in V: one query and four
gallery clips drawn without replacement from the gloss's other clips; the one-shot gallery keeps the first of the four.
100 trials, seed 0, saved in cache/trials/. Scored as evaluate.py's 4+1 / 1+1 (metrics.retrieve, Hit@1) with each
model's own similarity on its saved SSL embeddings. Pipeline check: evaluate.py's own SSL 4+1 and 1+1 trials rescored
from the same embeddings reproduce the stored Hit@1 within 0.05 (hard fail).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from data import CACHE, Bank  # noqa: E402
from evaluate import POPULATIONS, Population  # noqa: E402
from metrics import retrieve  # noqa: E402
from occlusion import load_model  # noqa: E402
from fixed_vocab import load_emb  # noqa: E402
import analysis as A  # noqa: E402

N_TRIALS = 100
SYSTEMS = {"S-G, SupCon": "S-G_u0", "S-G, InfoNCE": "S-G_u0_Linfonce", "S-G separated, SupCon": "S-G_u0_X",
           "H-G separated, InfoNCE": "H-G_u0_Linfonce_X"}


def make_trials(pop, seed=0):
    path = os.path.join(CACHE, "trials", f"{pop.name}_matched_1v4_n{N_TRIALS}_seed{seed}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["V"], z["q"], z["g"]
    by = {}
    for k, c in enumerate(pop.lab):
        by.setdefault(c, []).append(k)
    V = np.array(sorted(c for c, m in by.items() if len(m) >= 5))
    rng = np.random.default_rng(seed)
    q = np.zeros((N_TRIALS, len(V)), np.int64)
    g = np.zeros((N_TRIALS, len(V), 4), np.int64)
    for t in range(N_TRIALS):
        for i, c in enumerate(V):
            pick = rng.choice(np.array(by[c]), 5, replace=False)
            q[t, i], g[t, i] = pick[0], pick[1:]
    np.savez_compressed(path, V=V, q=q, g=g)
    return V, q, g


def hit1(sim, emb, lab, q, g):
    r = retrieve(sim, emb[q], emb[g], lab[q], lab[g])
    assert r["valid"].all()
    return float(np.asarray(r["hit@1"], dtype=float).mean() * 100)


def boot(d, rng, n=10_000):
    """crossed bootstrap over seeds (rows) and trials (columns) of a seeds x trials array"""
    S, T = d.shape
    m = [d[rng.integers(0, S, S)][:, rng.integers(0, T, T)].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    pop = Population(Bank(POPULATIONS["ssl"][0]), "ssl")
    lab = np.asarray(pop.lab)
    V, q, g = make_trials(pop)
    std = {n: pop.trials(k, False, 100) for n, k in (("1+1", 1), ("4+1", 4))}
    res = {"V": int(len(V)), "n_trials": N_TRIALS, "check": {}, "systems": {}}
    rng = np.random.default_rng(0)
    for disp, cfg in SYSTEMS.items():
        one, four = np.zeros((len(A.SEEDS), N_TRIALS)), np.zeros((len(A.SEEDS), N_TRIALS))
        for si, s in enumerate(A.SEEDS):
            run = f"{cfg}_s{s}"
            model = load_model(os.path.join(A.RUNS, run))
            emb = load_emb(run, "ssl", pop)
            sim = model.head.similarity
            stored = A.load(run)["ssl"]
            for n, tr in std.items():  # pipeline check against the stored protocol values
                got = float(np.mean([hit1(sim, emb, lab, qq, gg) for qq, gg in tr]))
                want = stored[n]["hit@1"]
                assert abs(got - want) < 0.05, (run, n, got, want)
                res["check"][f"{run} {n}"] = [got, want]
            for t in range(N_TRIALS):
                four[si, t] = hit1(sim, emb, lab, q[t], np.sort(g[t].ravel()))
                one[si, t] = hit1(sim, emb, lab, q[t], np.sort(g[t][:, 0]))
            print(run, round(one[si].mean(), 2), round(four[si].mean(), 2), flush=True)
        d = four - one
        res["systems"][disp] = {"config": cfg, "one_shot": float(one.mean()), "four_shot": float(four.mean()),
                                "gain": float(d.mean()), "gain_ci": boot(d, rng),
                                "one_shot_seed_means": one.mean(1).tolist(), "four_shot_seed_means": four.mean(1).tolist()}
    json.dump(res, open(os.path.join(HERE, "d25.json"), "w"), indent=1)
    print(json.dumps(res["systems"], indent=1))


if __name__ == "__main__":
    main()

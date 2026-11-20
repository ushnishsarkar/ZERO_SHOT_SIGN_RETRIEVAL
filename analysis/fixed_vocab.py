"""D14 / A2b: one-shot retrieval with a FIXED candidate vocabulary (protocol 1+1-fv), from saved target embeddings.

    python analysis/fixed_vocab.py   ->  analysis/fixed_vocab.json

Protocol (ANALYSIS_PLAN.md, D14): V = classes with clips from >= 2 distinct signers (unknown signers are unique).
Each trial draws one query per class in V; each query gets its own gallery of one clip per class in V, drawn
uniformly among that class's clips by other signers (never the query). Every query therefore competes against
exactly |V| classes. 20 trials, seed 0, saved in cache/trials/ and shared by every model.

Scored: the 24 joint-encoder main-grid configurations (S/E/H x G/P/F/T x SupCon/InfoNCE), seeds 0-2, with each
head's own similarity. Compared with 1+1-xs Hit@1 (Spearman over configurations; main contrasts with the crossed
bootstrap of analysis.py).
"""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from data import CACHE, Bank  # noqa: E402
from evaluate import POPULATIONS, Population  # noqa: E402
from occlusion import load_model  # noqa: E402
import analysis as A  # noqa: E402

N_TRIALS = 20
ARMS = [f"{g}-{h}" for g in "SEH" for h in "GPFT"]
LOSSES = ("supcon", "infonce")


def make_trials(pop, seed=0):
    path = os.path.join(CACHE, "trials", f"{pop.name}_1+1-fv_n{N_TRIALS}_seed{seed}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["V"], z["q"], z["g"]
    by = {}
    for k, c in enumerate(pop.lab):
        by.setdefault(c, []).append(k)
    V = np.array(sorted(c for c, m in by.items() if len(set(pop.sig[m])) >= 2))
    members = {c: np.array(by[c]) for c in V}
    rng = np.random.default_rng(seed)
    q = np.zeros((N_TRIALS, len(V)), np.int32)
    g = np.zeros((N_TRIALS, len(V), len(V)), np.int32)
    for t in range(N_TRIALS):
        for i, c in enumerate(V):
            qi = rng.choice(members[c])
            q[t, i] = qi
            for j, c2 in enumerate(V):
                pool = members[c2]
                pool = pool[(pool != qi) & (pop.sig[pool] != pop.sig[qi])]
                assert len(pool), (pop.name, c, c2)  # guaranteed by the >= 2 signers rule
                g[t, i, j] = rng.choice(pool)
    np.savez_compressed(path, V=V, q=q, g=g)
    return V, q, g


def emb_dir(run, name):
    for d in ("eval_v2", "eval"):  # eval_v2 holds the embeddings behind results_v2.json (what analysis.load reads)
        p = os.path.join(A.RUNS, run, d)
        if os.path.exists(os.path.join(p, f"{name}_emb.npy")):
            return p
    raise FileNotFoundError(run, name)


def load_emb(run, name, pop):
    d = emb_dir(run, name)
    for f in (f"{name}_uids.json", f"{name}_index.json"):
        if os.path.exists(os.path.join(d, f)):
            u = json.load(open(os.path.join(d, f)))
            uids = u["uids"] if isinstance(u, dict) else u
            break
    assert uids == pop.uids, (run, name)
    return torch.as_tensor(np.load(os.path.join(d, f"{name}_emb.npy")), device="cuda")


@torch.no_grad()
def hit1(sim_fn, emb, V, q, g, lab):
    """Mean over trials of Hit@1; the positive is the gallery item of the query's own class (column i)."""
    out = []
    for t in range(len(q)):
        hits = []
        for s in range(0, len(V), 256):
            qi = torch.as_tensor(q[t, s:s + 256], device="cuda").long()
            gi = torch.as_tensor(g[t, s:s + 256], device="cuda").long()       # [n, |V|]
            uniq, inv = torch.unique(gi, return_inverse=True)
            S = sim_fn(emb[qi], emb[uniq]).double()                          # [n, |uniq|]
            Sg = S.gather(1, inv)                                             # [n, |V|]
            own = torch.arange(s, s + len(qi), device="cuda")
            pos = Sg.gather(1, own[:, None])
            hits.append(((Sg > pos).sum(1) == 0).float().cpu())
        out.append(torch.cat(hits).mean().item() * 100)
    return float(np.mean(out))


def main():
    pops = {n: Population(Bank(POPULATIONS[n][0]), n) for n in A.TARGETS}
    trials = {n: make_trials(p) for n, p in pops.items()}
    info = {n: {"V": int(len(trials[n][0])), "listed": int(len(np.unique(pops[n].lab)))} for n in A.TARGETS}
    print(info, flush=True)
    res_f = os.path.join(HERE, "fixed_vocab.json")
    res = json.load(open(res_f)) if os.path.exists(res_f) else {"info": info, "runs": {}}
    for arm in ARMS:
        for loss in LOSSES:
            for s in A.SEEDS:
                run = A.run_name(arm, s, loss=loss)
                if run in res["runs"]:
                    continue
                model = load_model(os.path.join(A.RUNS, run))
                res["runs"][run] = {n: hit1(model.head.similarity, load_emb(run, n, pops[n]), *trials[n], pops[n].lab)
                                    for n in A.TARGETS}
                print(run, {k: round(v, 1) for k, v in res["runs"][run].items()}, flush=True)
                json.dump(res, open(res_f, "w"), indent=1)

    # comparison with 1+1-xs
    def fv_grid(a, loss):
        return np.array([[res["runs"][A.run_name(a, s, loss=loss)][t] for t in A.TARGETS] for s in A.SEEDS])

    cfg = [(a, l) for a in ARMS for l in LOSSES]
    xs = {c: A.grid(c[0] + ("" if c[1] == "supcon" else "~" + c[1]), "1+1-xs", "hit@1", 1.0) for c in cfg}
    fv = {c: fv_grid(*c) for c in cfg}
    m_xs, m_fv = [xs[c].mean() for c in cfg], [fv[c].mean() for c in cfg]
    rho = spearmanr(m_xs, m_fv).correlation
    rng = np.random.default_rng(0)
    contrasts = []
    pairs = ([((a, "infonce"), (a, "supcon")) for a in ARMS]
             + [((f"{g1}-{h}", "supcon"), (f"{g2}-{h}", "supcon")) for h in "GPFT"
                for g1, g2 in (("H", "E"), ("H", "S"), ("E", "S"))])
    for ca, cb in pairs:
        row = {"a": "%s/%s" % ca, "b": "%s/%s" % cb}
        for name, G in (("1+1-xs", xs), ("1+1-fv", fv)):
            d = G[ca] - G[cb]
            lo, hi = A.boot_ci(d, rng)
            row[name] = {"mean_diff": float(d.mean()), "ci": [float(lo), float(hi)]}
        row["same_sign"] = bool(np.sign(row["1+1-xs"]["mean_diff"]) == np.sign(row["1+1-fv"]["mean_diff"]))
        contrasts.append(row)
    res["summary"] = {"per_config": {"%s/%s" % c: {"1+1-xs": float(x), "1+1-fv": float(f)} for c, x, f in zip(cfg, m_xs, m_fv)},
                      "spearman": float(rho), "contrasts": contrasts,
                      "sign_changes": [f"{r['a']} - {r['b']}" for r in contrasts if not r["same_sign"]]}
    json.dump(res, open(res_f, "w"), indent=1)
    print("spearman", round(rho, 3), "sign changes:", res["summary"]["sign_changes"])


if __name__ == "__main__":
    main()

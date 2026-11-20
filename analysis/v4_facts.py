"""D20: reporting analyses for manuscript v4 (no training, CPU only). See ANALYSIS_PLAN.md D20.

    CUDA_VISIBLE_DEVICES= python analysis/v4_facts.py [--items 1 2 3 4 5 6]   ->  analysis/v4_facts.json (merged per item)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import analysis as A  # noqa: E402
import evaluate as ev  # noqa: E402
from data import Bank, features, resample_indices  # noqa: E402
from dtw_baseline import Lookup  # noqa: E402
from metrics import retrieve_gloss, summarize  # noqa: E402
from model import RetrievalModel  # noqa: E402
from v3_facts import g as grid6  # noqa: E402  (seed x target grid incl. deterministic references)

RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(HERE, "v4_facts.json")
S3 = (0, 1, 2)
REF, BEST, NCEX = "S-G_u0", "H-G_u0_Linfonce_X", "S-G_u0_Linfonce_X"
DTW = "baseline_dtw-isa"
SIGNER_CTRL = ("autsl", "slovo", "lsa64")  # every clip has a signer ID
N_BOOT = 10_000


def load_model_cpu(run):
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    import data
    data.T_OUT = cfg.get("frames", 64)
    proxies = ck["model"].get("head.proxies")
    m = RetrievalModel(cfg["arm"], alpha=cfg.get("alpha", 0.7), part_sep=cfg.get("part_sep", False),
                       init_c=cfg["init_c"], margin=cfg.get("margin", 0.0), loss=cfg.get("loss", "supcon"),
                       n_classes=(proxies.shape[0] if proxies is not None else ck["model"]["head.classifier.weight"].shape[0]
                                  if "head.classifier.weight" in ck["model"] else 0),
                       dim=cfg.get("dim", 128), clip_r=cfg.get("clip_r", 2.3))
    m.load_state_dict(ck["model"])
    return m.eval()


def population(run, name, banks):
    """Population with the run's saved embeddings (the directory that produced the results A.load reads)."""
    pop = ev.Population(banks[ev.POPULATIONS[name][0]], name)
    d = os.path.join(RUNS, run)
    if os.path.exists(os.path.join(d, "results_v2.json")):
        uids = json.load(open(os.path.join(d, "eval_v2", f"{name}_index.json")))["uids"]
        emb = np.load(os.path.join(d, "eval_v2", f"{name}_emb.npy"))
    else:
        idx = os.path.join(d, "eval", f"{name}_index.json")
        uids = (json.load(open(idx))["uids"] if os.path.exists(idx)
                else json.load(open(os.path.join(d, "eval", f"{name}_uids.json"))))
        emb = np.load(os.path.join(d, "eval", f"{name}_emb.npy"))
    assert uids == pop.uids, (run, name)
    pop.emb = torch.from_numpy(emb)
    return pop


def dtw_population(name, banks):
    pop = ev.Population(banks[ev.POPULATIONS[name][0]], name)
    z = np.load(os.path.join(RUNS, DTW, "dist", f"{name}.npz"))
    n = len(pop.ids)
    D = torch.full((n, n), float("nan"))
    D[z["pairs"][:, 0], z["pairs"][:, 1]] = torch.as_tensor(z["d"], dtype=torch.float32)
    D[z["pairs"][:, 1], z["pairs"][:, 0]] = torch.as_tensor(z["d"], dtype=torch.float32)
    lk = Lookup()
    lk.D = D
    pop.emb = torch.arange(n, dtype=torch.float64)[:, None]
    return pop, lk


def per_trial(model, pop, keep=None):
    """1+1-xs Hit@1 per saved trial; keep: boolean mask over the population (clips removed from queries and
    galleries). Returns (hit@1 per trial, total queries, total dropped)."""
    out, nq, nd = [], 0, 0
    for q, gal in pop.trials(1, True, 100):
        if keep is not None:
            q, gal = q[keep[q]], gal[keep[gal]]
        r = summarize(pop.run(model, q, gal, True))
        out.append(r["hit@1"])
        nq += r["n_queries"]
        nd += r["n_dropped"]
    return np.array(out), nq, nd


def boot2(d, rng):
    return [float(x) for x in A.boot_ci(d, rng)]


def boot3(d, rng, n=N_BOOT):
    """crossed bootstrap over seeds, targets and trials of d[seed, target, trial]"""
    ns, nt, nk = d.shape
    out = np.empty(n)
    for b in range(n):
        s, t, k = rng.integers(0, ns, ns), rng.integers(0, nt, nt), rng.integers(0, nk, nk)
        out[b] = d[np.ix_(s, t, k)].mean()
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


# ------------------------------------------------------------------ items
def item1(banks):
    out = {}
    for name in A.TARGETS:
        pop = ev.Population(banks[ev.POPULATIONS[name][0]], name)
        by = {}
        for k, c in enumerate(pop.lab):
            by.setdefault(c, []).append(k)
        two = [c for c, m in by.items() if len(m) >= 2]
        elig = [c for c in two if len(set(pop.sig[by[c]])) >= 2]
        qn, gsz, minpos = [], [], []
        for q, gal in pop.trials(1, True, 100):
            qn.append(len(q))
            for x in q:
                keep = gal[(pop.sig[gal] != pop.sig[x]) & (gal != x)]
                gsz.append(len(keep))
                minpos.append(int((pop.lab[keep] == pop.lab[x]).sum()))
        r = A.load(f"{REF}_s0")[name]["whole-xs"]
        unknown = int(sum(m["signer"] is None for m in (pop.bank.meta[i] for i in pop.ids)))
        out[name] = {"clips": len(pop.ids), "signs": len(by), "signs_ge2": len(two), "signs_eligible": len(elig),
                     "clips_without_signer_id": unknown,
                     "queries_per_trial": [int(min(qn)), float(np.mean(qn)), int(max(qn))],
                     "gallery_per_query": [int(min(gsz)), float(np.mean(gsz)), int(max(gsz))],
                     "min_positives_per_query": int(min(minpos)),
                     "whole_xs_queries": r["n_queries"], "whole_xs_dropped": r["n_dropped"]}
        assert min(minpos) >= 1, name
        print(name, out[name], flush=True)
    return out


def item3(banks):
    name = "include"
    meta = banks["include"].meta
    pop0 = ev.Population(banks["include"], name)
    keep = np.array([meta[i]["signer"] is not None for i in pop0.ids])
    assert (~keep).sum() == 27
    out = {"removed": int((~keep).sum())}
    for cfg in (REF, BEST):
        full, ident, nq, nd = [], [], [], []
        for s in S3:
            run = f"{cfg}_s{s}"
            model, pop = load_model_cpu(os.path.join(RUNS, run)), population(run, name, banks)
            f, _, _ = per_trial(model, pop)
            saved = A.load(run)[name]["1+1-xs"]["hit@1"]
            assert abs(f.mean() - saved) < 0.01, (run, f.mean(), saved)
            i, q, d = per_trial(model, pop, keep)
            full.append(f.mean()), ident.append(i.mean()), nq.append(q), nd.append(d)
        out[cfg] = {"full": full, "identified": ident, "queries": nq, "dropped": nd}
        print(cfg, out[cfg], flush=True)
    pop, lk = dtw_population(name, banks)
    f, _, _ = per_trial(lk, pop)
    saved = json.load(open(os.path.join(RUNS, DTW, "results.json")))[name]["1+1-xs"]["hit@1"]
    assert abs(f.mean() - saved) < 0.01, (f.mean(), saved)
    i, q, d = per_trial(lk, pop, keep)
    out[DTW] = {"full": [f.mean()], "identified": [i.mean()], "queries": [q], "dropped": [d]}
    print(DTW, out[DTW], flush=True)
    return out


def item2(facts, rng):
    idx = [A.TARGETS.index(t) for t in SIGNER_CTRL]
    systems = {"reference": REF, "angle DTW": DTW, "OpenHands SL-GCN": "baseline_openhands-slgcn",
               "SignCLIP method": "SignCLIP_noface", "S-G InfoNCE separated": NCEX, "best": BEST}
    G = {k: grid6(v, S3, "1+1-xs") for k, v in systems.items()}
    out = {"targets": list(SIGNER_CTRL),
           "means": {k: float(v[:, idx].mean()) for k, v in G.items()},
           "per_target": {k: [float(x) for x in v[:, idx].mean(0)] for k, v in G.items()}}
    for a, b in (("reference", "angle DTW"), ("best", "reference")):
        d = (G[a] - G[b])[:, idx]
        out[f"{a} - {b}"] = {"diff": float(d.mean()), "ci": boot2(d, rng)}
    inc = facts.get("3")
    if inc:  # four targets: add INCLUDE without unidentified clips
        col = {"reference": np.array(inc[REF]["identified"]), "best": np.array(inc[BEST]["identified"]),
               "angle DTW": np.repeat(inc[DTW]["identified"], 3)}
        for a, b in (("reference", "angle DTW"), ("best", "reference")):
            d = np.column_stack([(G[a] - G[b])[:, idx], col[a] - col[b]])
            out[f"4 targets: {a} - {b}"] = {"diff": float(d.mean()), "ci": boot2(d, rng)}
        out["4 targets means"] = {k: float(np.column_stack([G[k][:, idx], col[k]]).mean()) for k in col}
    print(out, flush=True)
    return out


def item4(rng):
    def trials(cfg):
        return np.array([json.load(open(os.path.join(RUNS, f"{cfg}_s{s}", "eval_fdmse", "per_trial.json")))
                         ["fdmse"]["1+1-xs"]["hit@1"] for s in S3])

    def whole(cfg):
        return np.array([json.load(open(os.path.join(RUNS, f"{cfg}_s{s}", "results_fdmse.json")))
                         ["fdmse"]["whole-xs"]["hit@1"] for s in S3])

    out = {}
    for proto, f in (("1+1-xs", trials), ("whole-xs", whole)):
        a, b = f(BEST), f(REF)
        d = a - b
        if d.ndim == 1:
            lo, hi = np.percentile([d[rng.integers(0, 3, 3)].mean() for _ in range(N_BOOT)], [2.5, 97.5])
        else:
            lo, hi = A.boot_ci(d, rng)  # crossed over seeds x trials
        out[proto] = {"best": float(a.mean()), "reference": float(b.mean()), "diff": float(d.mean()),
                      "ci": [float(lo), float(hi)]}
    print(out, flush=True)
    return out


def item5(rng):
    sys.path.insert(0, ROOT)
    from eval_dictionary import read_dir
    from paths import CISLR
    base = os.path.join(CISLR, "eval")
    gallery, queries = read_dir(os.path.join(base, "gallery_npz")), read_dir(os.path.join(base, "queries_npz"))
    words = sorted({c[0] for c in gallery})
    code = {w: i for i, w in enumerate(words)}
    q_words = [c[0] for c in queries]
    assert all(w in code for w in q_words)
    out = {"queries": len(queries), "gallery_words": len(words), "distinct_query_words": len(set(q_words))}
    saved = json.load(open(os.path.join(HERE, "dictionary_eval_cislr.json")))["per_run"]

    @torch.no_grad()
    def embed(model, clips, batch=256):
        embs = []
        for s in range(0, len(clips), batch):
            xs, ms = [], []
            for _, xy, valid, *_ in clips[s:s + batch]:
                t = resample_indices(len(xy), False, None)
                f, m = features(xy[t], valid[t])
                xs.append(torch.from_numpy(f)), ms.append(torch.from_numpy(m))
            embs.append(model(torch.stack(xs), torch.stack(ms)))
        return torch.cat(embs)

    g_lab = np.array([code[c[0]] for c in gallery])
    q_lab = np.array([code[w] for w in q_words])
    hits = {}
    for cfg in (REF, "S-G_u0_Linfonce", "S-G_u0_X", BEST):
        rows = []
        for s in S3:
            run = f"{cfg}_s{s}"
            model = load_model_cpu(os.path.join(RUNS, run))
            r = retrieve_gloss(model.head.similarity, embed(model, queries), embed(model, gallery), q_lab, g_lab)
            h = (1 / r["rr"] <= 1).astype(float) * 100
            assert abs(h.mean() - saved[run]["hit@1"]) < 0.1, (run, h.mean(), saved[run]["hit@1"])
            rows.append(h)
            print(run, round(h.mean(), 2), flush=True)
        hits[cfg] = np.array(rows)
    out["hit@1"] = {k: float(v.mean()) for k, v in hits.items()}
    for a in ("S-G_u0_Linfonce", "S-G_u0_X", BEST):
        d = hits[a] - hits[REF]
        out[f"{a} - {REF}"] = {"diff": float(d.mean()), "ci": boot2(d, rng)}
    print(out, flush=True)
    return out


def item6(banks, rng):
    sysr = {REF: [], BEST: [], NCEX: []}
    max_dev = [0.0]
    for cfg in sysr:
        for s in S3:
            run = f"{cfg}_s{s}"
            model = load_model_cpu(os.path.join(RUNS, run))
            row = []
            for name in A.TARGETS:
                f, _, _ = per_trial(model, population(run, name, banks))
                dev = abs(f.mean() - A.load(run)[name]["1+1-xs"]["hit@1"])
                assert dev < 0.05, (run, name, dev)  # D20 deviation note: CPU vs GPU tie-breaking (0.01 -> 0.05)
                max_dev[0] = max(max_dev[0], dev)
                row.append(f)
            sysr[cfg].append(row)
        print(cfg, "done", flush=True)
    P = {k: np.array(v) for k, v in sysr.items()}  # [seed, target, trial]
    pt = json.load(open(os.path.join(RUNS, DTW, "per_trial.json")))
    P[DTW] = np.repeat(np.array([pt[t]["1+1-xs"]["hit@1"] for t in A.TARGETS])[None], 3, 0)
    out = {"max_abs_dev_from_saved": max_dev[0]}
    for a, b in ((REF, DTW), (NCEX, REF), (BEST, REF)):
        d = P[a] - P[b]
        out[f"{a} - {b}"] = {"diff": float(d.mean()), "ci_seeds_targets": boot2(d.mean(2), rng),
                             "ci_seeds_targets_trials": boot3(d, rng)}
    print(out, flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", default=["1", "3", "2", "4", "5", "6"])
    a = ap.parse_args()
    torch.set_num_threads(8)
    facts = json.load(open(OUT)) if os.path.exists(OUT) else {}
    banks = {n: Bank(n) for n in A.TARGETS}
    for it in a.items:
        rng = np.random.default_rng(int(it))
        res = {"1": lambda: item1(banks), "2": lambda: item2(facts, rng), "3": lambda: item3(banks),
               "4": lambda: item4(rng), "5": lambda: item5(rng), "6": lambda: item6(banks, rng)}[it]()
        facts[it] = res
        json.dump(facts, open(OUT, "w"), indent=1, default=float)

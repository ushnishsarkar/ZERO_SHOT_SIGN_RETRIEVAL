"""D23: Lanza's (2026) episode protocol on our LSA64, INCLUDE and SSL clips, 50 trials. See ANALYSIS_PLAN.md D23.

    python analysis/d23_lanza_protocol.py   ->  analysis/d23.json      (CPU, saved embeddings only)
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d22_lanza_slovo import CFG, LANZA, ROOT, SEEDS, hit1, load_head, saved  # noqa: E402,F401

TRIALS = range(50)
TARGETS = {"lsa64": "signer_disjoint", "include": "clip_only", "ssl": "clip_only"}
LANZA_KEY = {"lsa64": "lsa64", "include": "include_oh", "ssl": "ssl400"}


# --- Lanza src/signcanon/data.py, re-implemented verbatim -------------------------------------------
def signer_disjoint_split(labels, signers, n_test_signers, n_val_signers, seed):
    rng = np.random.default_rng(seed)
    unique = sorted(set(signers.tolist()))
    if len(unique) <= 2 or unique == ["NA"]:
        order = rng.permutation(len(labels))
        a, b = int(0.34 * len(labels)), int(0.5 * len(labels))
        return order[b:], order[:a], order[a:b], "clip_only"
    rng.shuffle(unique)
    n_test = max(1, min(n_test_signers, len(unique) - 2))
    n_val = 0 if n_val_signers == 0 else max(1, min(n_val_signers, len(unique) - n_test - 1))
    test_set, val_set = set(unique[:n_test]), set(unique[n_test: n_test + n_val])
    test = np.array([i for i in range(len(labels)) if signers[i] in test_set])
    val = np.array([i for i in range(len(labels)) if signers[i] in val_set], dtype=int)
    adapt = np.array([i for i in range(len(labels)) if signers[i] not in test_set | val_set])
    return adapt, test, val, "signer_disjoint"


def sample_support(adapt_indices, labels, k, seed, classes=None):
    rng = np.random.default_rng(1000 + seed)
    by_class = defaultdict(list)
    for i in adapt_indices:
        if classes is None or labels[i] in classes:
            by_class[int(labels[i])].append(int(i))
    support = []
    for indices in by_class.values():
        rng.shuffle(indices)
        support += indices[:k]
    return np.array(support)


def cap_test_set(indices, limit, seed):
    if len(indices) <= limit:
        return indices
    return np.sort(np.random.default_rng(9000 + seed).choice(indices, limit, replace=False))


def episode(labels, signers, seed, test_cap=1200):
    n_sig = len(set(signers.tolist()))
    adapt, test, val, kind = signer_disjoint_split(labels, signers, max(1, int(n_sig * 0.25)),
                                                   max(1, int(n_sig * 0.2)), seed)
    probe = sample_support(adapt, labels, 1, seed)
    classes = sorted(set(labels[probe].tolist()) & set(labels[test].tolist()) & set(labels[val].tolist()))
    support = sample_support(adapt, labels, 1, seed, classes=set(classes))
    capped = cap_test_set(np.array([i for i in test if labels[i] in set(classes)]), test_cap, seed)
    return support, capped, kind
# -----------------------------------------------------------------------------------------------------


def lanza_published():
    acc = defaultdict(list)
    for f in glob.glob(os.path.join(LANZA, "paper_results", "cells", "s[0-3]_standard_rawrecipients.json")):
        for r in json.load(open(f)):
            if r["k"] == 1 and r["method"] == "proto":
                acc[r["target"]].append(r["accuracy"])
    return {t: {"mean": float(np.mean(acc[k])), "sd": float(np.std(acc[k], ddof=1)), "n": len(acc[k])}
            for t, k in LANZA_KEY.items()}


if __name__ == "__main__":
    import torch  # noqa: F401
    out = {"episodes": {}, "systems": {}, "check": {}, "lanza": lanza_published()}
    for tgt, kind in TARGETS.items():
        acc = {name: np.zeros((len(SEEDS), len(TRIALS))) for name in CFG}
        eps = None
        trials = np.load(os.path.join(ROOT, "cache", "trials", f"{tgt}_1+1-xs_n100_seed0.npz"))
        for name, tag in CFG.items():
            for si, s in enumerate(SEEDS):
                run = f"{tag}_s{s}"
                model = load_head(run)
                emb, idx, res = saved(run, tgt)
                lab, sig = np.array(idx["labels"]), np.array(idx["signers"])
                mine = np.mean([hit1(model, emb, lab, trials[f"q{t}"], trials[f"g{t}"], sig)[0] for t in range(100)])
                ref = res[tgt]["1+1-xs"]["hit@1"]
                assert abs(mine - ref) < 0.05, (run, tgt, mine, ref)
                out["check"][f"{run}/{tgt}"] = [round(float(mine), 3), ref]
                if eps is None:  # episodes depend only on the population, built once and reused for every run
                    uids = idx["uids"]
                    keep = np.arange(len(lab))
                    if tgt == "ssl":
                        c = Counter(lab.tolist())
                        keep = np.array([i for i in keep if c[lab[i]] >= 8])
                    L = lab[keep]
                    S = np.array(["NA"] * len(keep), dtype=object) if kind == "clip_only" else \
                        np.array([f"s{x}" for x in sig[keep]], dtype=object)
                    eps = []
                    for t in TRIALS:
                        sup, tst, k = episode(L, S, t)
                        assert k == kind and len(set(L[sup].tolist())) == len(sup)
                        if kind == "signer_disjoint":
                            assert not set(S[sup].tolist()) & set(S[tst].tolist())
                        eps.append((keep[sup], keep[tst]))
                    out["episodes"][tgt] = {"clips": int(len(keep)), "classes_total": int(len(set(L.tolist()))),
                                            "classes": [int(min(len(g) for g, _ in eps)), int(max(len(g) for g, _ in eps))],
                                            "test": [int(min(len(q) for _, q in eps)), int(max(len(q) for _, q in eps))]}
                    ref_uids = uids
                assert idx["uids"] == ref_uids
                for t, (g, q) in enumerate(eps):
                    a, bad = hit1(model, emb, lab, q, g)
                    assert bad == 0
                    acc[name][si, t] = a
                print(tgt, run, "check", round(float(mine), 3), ref, "mean", round(acc[name][si].mean(), 1), flush=True)
        for name, a in acc.items():
            out["systems"].setdefault(name, {})[tgt] = {
                "mean": float(a.mean()), "sd_trials": float(a.mean(0).std(ddof=1)),
                "sd_seeds": float(a.mean(1).std(ddof=1)), "per_seed": a.mean(1).round(2).tolist()}
    json.dump(out, open(os.path.join(HERE, "d23.json"), "w"), indent=1)
    print(json.dumps(out["episodes"]))
    for name, v in out["systems"].items():
        print(f"{name:24s}", "  ".join(f"{t} {v[t]['mean']:5.1f} ±{v[t]['sd_trials']:.1f} (seeds ±{v[t]['sd_seeds']:.1f})"
                                       for t in TARGETS))
    print("Lanza", {t: f"{v['mean']:.1f} ±{v['sd']:.1f}" for t, v in out["lanza"].items()})

"""D14 / A8: CISLR error analysis (descriptive) for the best CISLR configuration, seed 0.

    python analysis/cislr_errors.py   ->  analysis/cislr_errors.json

Ranks every query exactly as eval_dictionary.search does (and checks Hit@1 against dictionary_eval_cislr.json).
For failures (correct word not at rank 1): the rank of the correct word; the hand-detection rate (share of frames,
after the usual trimming, with either hand detected) of the query and of the correct entry. Category "landmark
failure" if either rate is below 0.5, else "other". Reported for a fixed random sample of 50 failures (seed 0, as
registered) and for all failures. The registered near-duplicate category needs duplicates.py, which covers the
cached datasets only, not CISLR: it is reported as not available. Lexical-variant judgements are not attempted.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from eval_dictionary import embed, read_dir  # noqa: E402
from metrics import retrieve_gloss  # noqa: E402
from occlusion import load_model  # noqa: E402

C = os.environ.get("HYPRET_CISLR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cislr"))  # as paths.CISLR
RUN = "H-G_u0_Linfonce_X_s0"
THR = 0.5


def table(name):
    with open(os.path.join(C, name), newline="") as f:
        return {r["uid"]: r["gloss"].strip().lower() for r in csv.DictReader(f)}


def hand_rate(valid):
    return float(valid[:, :42].any(1).mean())


def main():
    proto, test = table("prototype.csv"), table("test.csv")
    G = read_dir(os.path.join(C, "eval", "gallery_npz"))
    Q = read_dir(os.path.join(C, "eval", "queries_npz"))
    vid = lambda c: os.path.splitext(os.path.basename(c[3]))[0]  # noqa: E731
    words = sorted(set(proto.values()))
    code = {w: i for i, w in enumerate(words)}
    g_lab = np.array([code[proto[vid(c)]] for c in G])
    q_lab = np.array([code[test[vid(c)]] for c in Q])
    model = load_model(os.path.join(ROOT, "runs", RUN))
    r = retrieve_gloss(model.head.similarity, embed(model, Q), embed(model, G), q_lab, g_lab)
    assert r["valid"].all()
    rank = np.rint(1 / np.asarray(r["rr"])).astype(int)
    hit1 = float((rank <= 1).mean() * 100)
    want = json.load(open(os.path.join(HERE, "dictionary_eval_cislr.json")))["per_run"][RUN]["hit@1"]
    assert abs(hit1 - want) < 1e-9, (hit1, want)

    entry = {l: i for i, l in enumerate(g_lab)}  # one gallery clip per word
    qr = np.array([hand_rate(c[2]) for c in Q])
    gr = np.array([hand_rate(G[entry[l]][2]) for l in q_lab])
    fail = np.flatnonzero(rank > 1)
    sample = np.sort(np.random.default_rng(0).choice(fail, 50, replace=False))

    def describe(idx):
        lm = (qr[idx] < THR) | (gr[idx] < THR)
        return {"n": int(len(idx)), "landmark_failure": int(lm.sum()), "other": int((~lm).sum()),
                "near_duplicate": "not available (duplicates.py covers the cached datasets only)",
                "rank_correct": {"median": float(np.median(rank[idx])), "le10": int((rank[idx] <= 10).sum()),
                                 "le100": int((rank[idx] <= 100).sum()), "gt1000": int((rank[idx] > 1000).sum())}}

    ok = np.flatnonzero(rank == 1)
    out = {"run": RUN, "hit@1": hit1, "n_queries": int(len(Q)), "threshold": THR,
           "sample50": describe(sample), "all_failures": describe(fail),
           "sample_items": [{"query": vid(Q[i]), "word": words[q_lab[i]], "rank": int(rank[i]),
                             "hand_rate_query": qr[i], "hand_rate_entry": gr[i]} for i in sample],
           "hand_rate_median": {"query_success": float(np.median(qr[ok])), "query_failure": float(np.median(qr[fail])),
                                "entry_success": float(np.median(gr[ok])), "entry_failure": float(np.median(gr[fail]))}}
    json.dump(out, open(os.path.join(HERE, "cislr_errors.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "sample_items"}, indent=1))


if __name__ == "__main__":
    main()

"""D26: CISLR gallery-size sweep with fixed queries (no training).

    python analysis/d26_cislr_sweep.py   ->  analysis/d26.json

Protocol (the analysis plan, D26): all 2,285 queries; the gallery always holds the entries of the 1,363 queried words,
and distractor entries are added at random from the other words up to 2,000, 3,000, 4,000 and 4,765 entries (20 draws
per intermediate size, seed 0, the same draws for every system). Scoring as eval_dictionary.search
(metrics.retrieve_gloss). Check: the full gallery reproduces dictionary_eval_cislr.json within 1e-9.
"""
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
C = os.path.join(C, "eval")
SIZES = (2000, 3000, 4000)
N_DRAWS = 20
SYSTEMS = {"S-G, SupCon": "S-G_u0", "S-G, InfoNCE": "S-G_u0_Linfonce", "S-G separated, SupCon": "S-G_u0_X",
           "H-G separated, InfoNCE": "H-G_u0_Linfonce_X", "Untrained encoder": "untrained_S-G", "Raw keypoints": "raw-all"}


def model_for(run):
    if run.startswith("raw-"):
        from baseline_raw import RawBaseline
        return RawBaseline(run[4:]).cuda().eval()
    return load_model(os.path.join(ROOT, "runs", run))


def main():
    gallery, queries = read_dir(os.path.join(C, "gallery_npz")), read_dir(os.path.join(C, "queries_npz"))
    words = sorted({c[0] for c in gallery})
    code = {w: i for i, w in enumerate(words)}
    g_lab = np.array([code[c[0]] for c in gallery])
    q_lab = np.array([code[c[0]] for c in queries])
    assert len(set(g_lab)) == len(g_lab)  # one entry per word
    queried = np.flatnonzero(np.isin(g_lab, np.unique(q_lab)))
    others = np.flatnonzero(~np.isin(g_lab, np.unique(q_lab)))
    rng = np.random.default_rng(0)
    galleries = {len(queried): [queried]}
    for n in SIZES:
        galleries[n] = [np.sort(np.concatenate([queried, rng.choice(others, n - len(queried), replace=False)]))
                        for _ in range(N_DRAWS)]
    galleries[len(g_lab)] = [np.arange(len(g_lab))]
    want = json.load(open(os.path.join(HERE, "dictionary_eval_cislr.json")))["per_run"]
    res = {"n_queries": int(len(q_lab)), "n_queried_words": int(len(queried)), "sizes": sorted(galleries),
           "draws": N_DRAWS, "systems": {}}
    for disp, cfg in SYSTEMS.items():
        runs = [cfg] if cfg.startswith("raw-") else [f"{cfg}_s0"] if cfg.startswith("untrained") else [f"{cfg}_s{s}" for s in (0, 1, 2)]
        per = {}
        for run in runs:
            model = model_for(run)
            sim = model.head.similarity
            G, Q = embed(model, gallery), embed(model, queries)
            per[run] = {}
            for n, gs in galleries.items():
                h, m = [], []
                for gi in gs:
                    r = retrieve_gloss(sim, Q, G[gi], q_lab, g_lab[gi])
                    assert r["valid"].all()
                    rank = 1 / np.asarray(r["rr"])
                    h.append(float((rank <= 1).mean() * 100)), m.append(float((1 / rank).mean()))
                per[run][n] = {"hit@1": float(np.mean(h)), "mrr": float(np.mean(m))}
            full = per[run][len(g_lab)]["hit@1"]
            assert abs(full - want[run]["hit@1"]) < 1e-9, (run, full, want[run]["hit@1"])
            print(run, {n: round(v["hit@1"], 2) for n, v in per[run].items()}, flush=True)
        res["systems"][disp] = {"config": cfg, "per_run": per,
                                "hit@1": {n: float(np.mean([per[r][n]["hit@1"] for r in runs])) for n in galleries},
                                "mrr": {n: float(np.mean([per[r][n]["mrr"] for r in runs])) for n in galleries}}
    json.dump(res, open(os.path.join(HERE, "d26.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

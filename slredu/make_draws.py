"""Random reference and query draws of the 1+1 and 4+1 galleries. No model is involved.

    python slredu/make_draws.py --check     # regenerate and compare with slredu/draws.npz
    python slredu/make_draws.py --out F     # write them to F

100 draws per fold; draw d of fold f uses numpy default_rng([20261230, f, d]). Per sign: four training clips, uniformly and
without replacement (the first is the 1+1 reference), then one test clip (used only by the one-query-per-sign results).
Entries are 0-based positions in the official fold<f>_train_set.csv and fold<f>_test_set.csv (splits/SI).
"""
import argparse
import os

import numpy as np

from common import CORRUPT, DATA, DRAW_SEED, DRAWS, HERE, folds, sign


def make(data):
    F = folds(data)
    signs = sorted({sign(v) for v in F[1][0]})
    assert len(signs) == 369
    out = {"sign_ids": np.array(signs)}
    for f, (tr, te) in F.items():
        A, Q = {s: [] for s in signs}, {s: [] for s in signs}
        for i, v in enumerate(tr):
            if v not in CORRUPT:
                A[sign(v)].append(i)
        for i, v in enumerate(te):
            Q[sign(v)].append(i)
        ref, qry = np.zeros((DRAWS, 369, 4), np.int32), np.zeros((DRAWS, 369), np.int32)
        for d in range(DRAWS):
            r = np.random.default_rng([DRAW_SEED, f, d])
            for k, s in enumerate(signs):
                ref[d, k] = r.choice(A[s], 4, replace=False)
            for k, s in enumerate(signs):
                qry[d, k] = r.choice(Q[s])
        out[f"fold{f}_reference_rows"], out[f"fold{f}_query_rows"] = ref, qry
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    new = make(a.data)
    if a.check:
        old = np.load(os.path.join(HERE, "draws.npz"))
        assert set(old.files) == set(new) and all(np.array_equal(old[k], new[k]) for k in new), "draws differ"
        print("draws.npz reproduced")
    if a.out:
        np.savez_compressed(a.out, **new)

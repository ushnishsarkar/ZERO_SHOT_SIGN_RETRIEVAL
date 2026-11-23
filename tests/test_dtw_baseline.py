"""The batched GPU DTW must equal the reference implementations exactly."""
import numpy as np
import pytest
import torch
from dtaidistance import dtw_ndim

import os

from data import CACHE, Bank
from dtw_baseline import KINDS, Sequences, pair_distances

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
              pytest.mark.skipif(not os.path.exists(os.path.join(CACHE, "lsa64_xy.npy")),
                                 reason="needs the keypoint cache (prep.py)")]


def naive_dtw(a, b):
    """Plain O(nm) DTW, Euclidean local cost, unnormalised sum."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = np.linalg.norm(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]


@pytest.mark.parametrize("bank", ["lsa64", "wlpsl"])
def test_ndtw_matches_dtaidistance(bank):
    b = Bank(bank)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(b.meta), 12, replace=False)
    seqs = [KINDS["ndtw"][0](*b.clip(i)) for i in idx]
    pairs = np.array([(i, j) for i in range(12) for j in range(i + 1, 12)])
    got = pair_distances(Sequences(seqs, "cuda"), pairs, squared=True)
    ref = [np.mean([dtw_ndim.distance_fast(seqs[i][:, k].astype(np.float64), seqs[j][:, k].astype(np.float64))
                    for k in range(42)]) for i, j in pairs]
    np.testing.assert_allclose(got, ref, rtol=1e-5)  # float32 kernel vs float64 reference


def test_isa_matches_naive():
    b = Bank("lsa64")
    rng = np.random.default_rng(1)
    idx = rng.choice(len(b.meta), 6, replace=False)
    seqs = [KINDS["isa"][0](*b.clip(i)) for i in idx]
    pairs = np.array([(i, j) for i in range(6) for j in range(i + 1, 6)])
    got = pair_distances(Sequences(seqs, "cuda"), pairs, squared=False)
    ref = [naive_dtw(seqs[i][:, 0].astype(np.float64), seqs[j][:, 0].astype(np.float64)) for i, j in pairs]
    np.testing.assert_allclose(got, ref, rtol=1e-5)  # fp32 local costs, float64 accumulation


def test_isa_features_basic():
    b = Bank("lsa64")
    f = KINDS["isa"][0](*b.clip(0))
    assert f.shape == (30, 1, 990) and np.isfinite(f).all() and (f >= 0).all() and (f <= np.pi + 1e-6).all()

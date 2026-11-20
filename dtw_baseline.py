"""Learning-free DTW retrieval baselines from two published methods.

    python dtw_baseline.py --kind ndtw   # nDTWpp (Jiang et al., WMT 2025; pose-evaluation toolkit)
    python dtw_baseline.py --kind isa    # inter-segment-angle DTW (Dong, ISVC 2025)

ndtw: the best retrieval metric of Jiang et al. (2025), "nDTWpp" =
  DTW + MaskFill1.0 + Norm. + Hands-Only, as constructed by the authors' code
  (github.com/sign-language-processing/pose-evaluation, commit 2769b6f,
  DTWDTAIImplementationDistanceMeasure): the 42 hand keypoints, coordinates
  normalised by the shoulders, undetected keypoints filled with 1.0, no
  trimming or frame interpolation; for every keypoint a separate DTW over its
  trajectory (dtaidistance dtw_ndim: squared Euclidean local cost, distance =
  sqrt of the accumulated cost), and the mean over keypoints.
isa: Dong (2025), re-implemented from the paper (no code was released): the
  unsigned angle between every pair of the 45 bone vectors (20 per hand along
  the MediaPipe hand tree; shoulder-shoulder and both upper arms and forearms),
  990 per frame; an arm and its hand are zeroed when the elbow angle exceeds
  116 degrees in every frame where the arm is visible; undetected angles are
  interpolated over time; linear resampling to 30 frames; one DTW with
  Euclidean local cost, unnormalised.
Both use the cached 2-D landmarks (pixel aspect, centred and scaled by the
shoulders), i.e. exactly the input of the learned encoders; the papers use
MediaPipe's 3-D output. Similarity is -distance.

Cost: nDTWpp runs 42 DTWs per pair at native length, so the matrix is computed
only for the (query, gallery) pairs used by the saved trials of the trial
protocols (4+1, 1+1, 31-way, each +/- cross-signer); only those protocols are
reported. Writes runs/baseline_dtw-<kind>/results.json.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from numba import cuda, float32

import evaluate as ev
from data import Bank

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = ["autsl", "slovo", "include", "lsa64", "wlpsl", "ssl"]

# ---------------------------------------------------------------- features
T_ISA = 30
THETA = 116.0
HAND_TREE = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
             (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 49, 50, 51, 52, 53, 54
BODY_BONES = [(L_SH, R_SH), (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR)]
BONES = HAND_TREE + [(21 + a, 21 + b) for a, b in HAND_TREE] + BODY_BONES
BONE_ARM = np.array([0] * 20 + [1] * 20 + [-1, 0, 0, 1, 1])   # 0 left, 1 right, -1 both shoulders
PAIRS = np.array([(i, j) for i in range(len(BONES)) for j in range(i + 1, len(BONES))])  # 990


def fill_resample(f, ok, t_out):
    """[T, F] values valid where ok -> [t_out, F]: gaps interpolated over time
    (zero where never valid), then linear resampling to t_out frames."""
    T, F = f.shape
    t = np.arange(T)
    out = np.zeros((T, F), np.float32)
    for k in np.flatnonzero(ok.any(0)):
        out[:, k] = np.interp(t, t[ok[:, k]], f[ok[:, k], k])
    grid = np.linspace(0, T - 1, t_out)
    lo = np.floor(grid).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (grid - lo)[:, None].astype(np.float32)
    return out[lo] * (1 - w) + out[hi] * w


def angle(u, v):
    cos = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-8)
    return np.arccos(np.clip(cos, -1, 1))


def inactive_arms(xy, valid):
    """[left, right]: True if the elbow angle stays above THETA wherever the arm is visible."""
    out = []
    for sh, el, wr in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)):
        ok = valid[:, sh] & valid[:, el] & valid[:, wr]
        ang = np.degrees(angle(xy[ok, sh] - xy[ok, el], xy[ok, wr] - xy[ok, el]))
        out.append(bool((ang > THETA).all()))
    return out


def isa_seq(xy, valid):
    a, b = np.array(BONES).T
    vec, bok = xy[:, b] - xy[:, a], valid[:, a] & valid[:, b]
    ang = angle(vec[:, PAIRS[:, 0]], vec[:, PAIRS[:, 1]]).astype(np.float32)   # [T, 990]
    f = fill_resample(ang, bok[:, PAIRS[:, 0]] & bok[:, PAIRS[:, 1]], T_ISA)
    for side, off in enumerate(inactive_arms(xy, valid)):
        if off:
            f[:, (BONE_ARM[PAIRS[:, 0]] == side) | (BONE_ARM[PAIRS[:, 1]] == side)] = 0
    return f[:, None, :]                                     # [30, 1 "keypoint", 990]


def ndtw_seq(xy, valid):
    h = xy[:, :42].copy()
    h[~valid[:, :42]] = 1.0                                 # MaskFill1.0
    return h                                                # [T, 42, 2]


# kind -> (sequence fn, squared local cost with sqrt of the total (dtaidistance) or plain Euclidean)
KINDS = {"ndtw": (ndtw_seq, True), "isa": (isa_seq, False)}


# ---------------------------------------------------------------- batched DTW
def dtw_last(cost, lq, lg):
    """cost [M, Lq, Lg] (padded) -> accumulated DTW cost at (lq-1, lg-1) per row, by
    anti-diagonal wavefront; cells beyond a row's lengths never feed that cell."""
    M, Lq, Lg = cost.shape
    D = torch.full((M, Lq + 1, Lg + 1), float("inf"), device=cost.device, dtype=cost.dtype)
    D[:, 0, 0] = 0
    for s in range(2, Lq + Lg + 1):
        i = torch.arange(max(1, s - Lg), min(Lq, s - 1) + 1, device=cost.device)
        j = s - i
        best = torch.minimum(torch.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
        D[:, i, j] = cost[:, i - 1, j - 1] + best
    return D[torch.arange(M, device=cost.device), lq, lg]


class Sequences:
    """All clips of a population packed on the GPU: [sum T, K, C] plus offsets and lengths."""

    def __init__(self, seqs, device):
        self.len = torch.tensor([len(s) for s in seqs], device=device)
        self.off = torch.cumsum(self.len, 0) - self.len
        self.data = torch.as_tensor(np.concatenate(seqs), device=device)

    def batch(self, idx, L):
        t = torch.minimum(torch.arange(L, device=idx.device)[None], self.len[idx, None] - 1)
        return self.data[self.off[idx, None] + t]           # [P, L, K, C]


MAXL = 512   # longest clip in any population is 489 frames
ROW = MAXL + 1   # compile-time constant for the kernel's local rows


@cuda.jit
def _traj_dtw_kernel(data, off, lens, pairs, out):
    """One thread per (pair, keypoint): DTW of that keypoint's trajectories with
    squared Euclidean local cost (as dtaidistance dtw_ndim), two rolling rows."""
    t = cuda.grid(1)
    K = data.shape[1]
    if t >= pairs.shape[0] * K:
        return
    p, k = t // K, t % K
    a, b = pairs[p, 0], pairs[p, 1]
    la, lb, oa, ob = lens[a], lens[b], off[a], off[b]
    rows = cuda.local.array((2, ROW), float32)
    inf = float32(math.inf)
    rows[0, 0] = 0.0
    for j in range(1, lb + 1):
        rows[0, j] = inf
    for i in range(1, la + 1):
        prev, cur = (i - 1) % 2, i % 2
        rows[cur, 0] = inf
        for j in range(1, lb + 1):
            c = float32(0.0)
            for d in range(data.shape[2]):
                diff = data[oa + i - 1, k, d] - data[ob + j - 1, k, d]
                c += diff * diff
            m = rows[prev, j]
            if rows[cur, j - 1] < m:
                m = rows[cur, j - 1]
            if rows[prev, j - 1] < m:
                m = rows[prev, j - 1]
            rows[cur, j] = c + m
    out[p, k] = math.sqrt(rows[la % 2, lb])


def traj_distances(S, pairs, chunk=1_000_000):
    """nDTWpp: per-keypoint trajectory DTW (sqrt of accumulated squared cost), mean over keypoints."""
    assert int(S.len.max()) <= MAXL
    data = cuda.as_cuda_array(S.data.float().contiguous())
    off, lens = cuda.as_cuda_array(S.off.int()), cuda.as_cuda_array(S.len.int())
    K = S.data.shape[1]
    out = np.empty(len(pairs))
    for s in range(0, len(pairs), chunk):
        p = torch.as_tensor(pairs[s:s + chunk], device=S.data.device, dtype=torch.int32)
        res = torch.empty(len(p), K, device=p.device, dtype=torch.float32)
        threads = len(p) * K
        _traj_dtw_kernel[(threads + 127) // 128, 128](data, off, lens, cuda.as_cuda_array(p),
                                                      cuda.as_cuda_array(res))
        out[s:s + len(p)] = res.double().mean(1).cpu().numpy()
    return out


def pair_distances(S, pairs, squared, budget=3e9):
    """Distances for pairs [n, 2] (positions into S). squared: nDTWpp kernel;
    otherwise one DTW per pair with Euclidean local cost (exact fp32 cdist,
    float64 accumulation), in chunks that fit a GPU memory budget in bytes."""
    if squared:
        return traj_distances(S, pairs)
    dev = S.data.device
    K, C = S.data.shape[1:]
    p = torch.as_tensor(pairs, device=dev)
    order = torch.argsort(torch.maximum(S.len[p[:, 0]], S.len[p[:, 1]]), descending=True)
    out = torch.empty(len(p), device=dev, dtype=torch.float64)
    s = 0
    while s < len(p):
        L = int(torch.maximum(S.len[p[order[s], 0]], S.len[p[order[s], 1]]))
        per_pair = 2 * L * K * C * 4 + K * (L + 1) ** 2 * 24      # gathered frames + cost and DP tables
        n = max(1, int(budget // per_pair))
        sel = order[s:s + n]
        q, g = p[sel, 0], p[sel, 1]
        Lq, Lg = int(S.len[q].max()), int(S.len[g].max())
        Q, G = S.batch(q, Lq), S.batch(g, Lg)                # [P, L, K, C]
        Q = Q.permute(0, 2, 1, 3).reshape(-1, Lq, C)
        G = G.permute(0, 2, 1, 3).reshape(-1, Lg, C)
        cost = torch.cdist(Q, G, compute_mode="donot_use_mm_for_euclid_dist").double()
        del Q, G
        rep = lambda x: x.repeat_interleave(K)
        out[sel] = dtw_last(cost, rep(S.len[q]), rep(S.len[g])).view(-1, K).mean(1)
        s += n
    return out.cpu().numpy()


# ---------------------------------------------------------------- evaluation
TRIAL_PROTOCOLS = [p + xs for p in ev.TRIAL_PROTOCOLS for xs in ("", "-xs")]


class Lookup:
    """'Embeddings' are population positions; similarity = -distance from a
    matrix that holds only the computed pairs (NaN elsewhere, which is refused)."""

    def __init__(self):
        self.D, self.head = None, self

    def similarity(self, q, g):
        block = self.D[q[:, 0].long().cpu()][:, g[:, 0].long().cpu()]
        assert not torch.isnan(block).any(), "a requested pair was not computed"
        return -block.to(q.device)


def needed_pairs(pop, n_trials):
    N = len(pop.ids)
    mask = np.zeros((N, N), bool)
    for proto in TRIAL_PROTOCOLS:
        n_gallery, n_way = ev.TRIAL_PROTOCOLS[proto.removesuffix("-xs")]
        for q, g in pop.trials(n_gallery, proto.endswith("-xs"), n_trials, n_way=n_way):
            mask[np.ix_(q, g)] = True
    mask |= mask.T
    return np.argwhere(np.triu(mask, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=list(KINDS), required=True)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--populations", nargs="+", default=TARGETS)
    a = ap.parse_args()
    seq_fn, squared = KINDS[a.kind]
    run = os.path.join(HERE, "runs", f"baseline_dtw-{a.kind}")
    os.makedirs(os.path.join(run, "dist"), exist_ok=True)
    out_f, trial_f = os.path.join(run, "results.json"), os.path.join(run, "per_trial.json")
    res = json.load(open(out_f)) if os.path.exists(out_f) else {"best_epoch": -1}
    per_trial = json.load(open(trial_f)) if os.path.exists(trial_f) else {}
    lookup = Lookup()
    for name in a.populations:
        if name in res:
            print("skip", name)
            continue
        bank = Bank(ev.POPULATIONS[name][0])
        pop = ev.Population(bank, name)
        pop.emb = torch.arange(len(pop.ids), device="cuda", dtype=torch.float64)[:, None]
        dist_f = os.path.join(run, "dist", f"{name}.npz")
        if os.path.exists(dist_f):
            z = np.load(dist_f)
            pairs, d = z["pairs"], z["d"]
        else:
            t0 = time.time()
            pairs = needed_pairs(pop, a.trials)
            S = Sequences([seq_fn(*bank.clip(i)) for i in pop.ids], "cuda")
            d = pair_distances(S, pairs, squared)
            np.savez(dist_f, pairs=pairs, d=d)
            print(f"  {name}: {len(pairs)} pairs, {time.time() - t0:.0f}s", flush=True)
        D = torch.full((len(pop.ids), len(pop.ids)), float("nan"))
        D[pairs[:, 0], pairs[:, 1]] = torch.as_tensor(d, dtype=torch.float32)
        D[pairs[:, 1], pairs[:, 0]] = torch.as_tensor(d, dtype=torch.float32)
        lookup.D = D
        res[name], per_trial[name] = {}, {}
        for proto in TRIAL_PROTOCOLS:
            r, trials = ev.run_protocol(lookup, pop, proto, a.trials)
            res[name][proto], per_trial[name][proto] = r, trials
            print(f"  {name:9s} {proto:11s} hit@1 {r['hit@1']:6.2f} ±{r['hit@1_sd']:.2f} "
                  f"MAP@R {r['map@r']:.4f} (q={r['n_queries']})", flush=True)
        json.dump(res, open(out_f, "w"), indent=1)
        json.dump(per_trial, open(trial_f, "w"))

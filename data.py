"""Cached keypoints -> fixed-length model inputs, plus a P x K batch sampler.

Joint layout (55): 0-20 left hand, 21-41 right hand, 42-54 upper body
(nose, L/R eye, L/R ear, mouth L/R, L/R shoulder, L/R elbow, L/R wrist).
Per-joint channels (7): x, y, x_rel, y_rel, vx, vy, valid, where *_rel is
relative to the wrist (hands) or the per-frame shoulder midpoint (body).
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

T_OUT = 64
PARTS = {"body": slice(42, 55), "left": slice(0, 21), "right": slice(21, 42)}
BODY_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11]
FLIP_PERM = np.array(list(range(21, 42)) + list(range(21)) + [42 + i for i in BODY_SWAP])
L_SH, R_SH = 42 + 7, 42 + 8
N_CH = 7


class Bank:
    """One dataset's cached arrays (memory-mapped) and clip metadata."""

    def __init__(self, name):
        self.name = name
        self.xy = np.load(os.path.join(CACHE, f"{name}_xy.npy"), mmap_mode="r")
        self.valid = np.load(os.path.join(CACHE, f"{name}_valid.npy"), mmap_mode="r")
        self.meta = json.load(open(os.path.join(CACHE, f"{name}_meta.json")))

    def clip(self, i):
        m = self.meta[i]
        s = slice(m["offset"], m["offset"] + m["length"])
        return np.asarray(self.xy[s], dtype=np.float32), np.asarray(self.valid[s])

    def select(self, split=None, drop_labels=()):
        return [i for i, m in enumerate(self.meta)
                if (split is None or m["split"] == split) and m["label"] not in drop_labels]


def resample_indices(n, train, rng):
    if train and n > 4:
        keep = rng.uniform(0.8, 1.0) * n
        start = rng.uniform(0, n - keep)
        idx = np.linspace(start, start + keep - 1, T_OUT)
    else:
        idx = np.linspace(0, n - 1, T_OUT)
    return np.clip(np.round(idx), 0, n - 1).astype(int)


def augment(xy, valid, rng):
    if rng.random() < 0.5:
        xy = xy[:, FLIP_PERM] * np.array([-1.0, 1.0], dtype=np.float32)
        valid = valid[:, FLIP_PERM]
    a = np.deg2rad(rng.uniform(-15, 15))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    xy = xy @ rot.T * rng.uniform(0.85, 1.15) + rng.uniform(-0.1, 0.1, 2).astype(np.float32)
    xy[~valid] = 0.0
    return xy, valid


def features(xy, valid):
    """[T, 55, 2], [T, 55] -> [T, 55, 7] features, [T, 3] part masks."""
    rel = np.zeros_like(xy)
    for hand, wrist in ((slice(0, 21), 0), (slice(21, 42), 21)):
        ok = valid[:, hand] & valid[:, wrist:wrist + 1]
        rel[:, hand] = np.where(ok[..., None], xy[:, hand] - xy[:, wrist:wrist + 1], 0)
    sh = valid[:, L_SH] & valid[:, R_SH]
    mid = (xy[:, L_SH] + xy[:, R_SH]) / 2
    ok = valid[:, 42:] & sh[:, None]
    rel[:, 42:] = np.where(ok[..., None], xy[:, 42:] - mid[:, None], 0)

    vel = np.zeros_like(xy)
    ok = valid[1:] & valid[:-1]
    vel[1:] = np.where(ok[..., None], xy[1:] - xy[:-1], 0)

    feats = np.concatenate([xy, rel, vel, valid[..., None].astype(np.float32)], -1)
    masks = np.stack([valid[:, p].any(1) for p in PARTS.values()], 1)
    return feats.astype(np.float32), masks


class ClipDataset(Dataset):
    def __init__(self, bank, indices, train=False, seed=0, temporal_aug=True, spatial_aug=True):
        self.bank, self.indices, self.train = bank, list(indices), train
        self.seed, self.epoch = seed, 0
        self.temporal_aug, self.spatial_aug = temporal_aug, spatial_aug  # D40 augmentation ablation

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        # item is a position into self.indices, or (position, step) from PKSampler
        k, step = item if isinstance(item, tuple) else (item, 0)
        i = self.indices[k]
        rng = np.random.default_rng((self.seed, self.epoch, step, k))
        xy, valid = self.bank.clip(i)
        t = resample_indices(len(xy), self.train and self.temporal_aug, rng)
        xy, valid = xy[t], valid[t]
        if self.train and self.spatial_aug:
            xy, valid = augment(xy, valid, rng)
        feats, masks = features(xy, valid)
        return torch.from_numpy(feats), torch.from_numpy(masks), k


class PKSampler:
    """Batches of P classes x K clips, preferring K distinct signers."""

    def __init__(self, labels, signers, P, K, steps, seed=0):
        self.P, self.K, self.steps, self.seed, self.epoch = P, K, steps, seed, 0
        self.by_class = {}
        for k, (lab, sig) in enumerate(zip(labels, signers)):
            self.by_class.setdefault(lab, []).append((k, sig))
        self.classes = [c for c, v in self.by_class.items() if len(v) >= 2]

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.steps

    def __iter__(self):
        rng = np.random.default_rng((self.seed, self.epoch))
        for step in range(self.steps):
            batch = []
            for c in rng.choice(len(self.classes), self.P, replace=False):
                items = self.by_class[self.classes[c]]
                order = rng.permutation(len(items))
                seen, first, rest = set(), [], []
                for j in order:
                    k, sig = items[j]
                    (rest if sig in seen else first).append(k)
                    seen.add(sig)
                pick = (first + rest)[:self.K]
                batch += [(k, step) for k in pick]
            yield batch

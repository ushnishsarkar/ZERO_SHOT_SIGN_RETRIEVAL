"""Keypoint cache of the 22,631 usable SL-ReDu clips, with prep.process unchanged.

    python slredu/build_cache.py [--data data/slredu] [--workers 16]    -> <data>/cache/gsl_{xy,valid}.npy, gsl_meta.json

Clips follow the order of isolated_GSL_corpus.csv. Clips without a detected hand are kept. A missing landmark file stops the build.
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

import numpy as np

from common import CORRUPT, DATA, sign, signer
import prep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None, help="default: <data>/cache")
    a = ap.parse_args()
    out = a.out or os.path.join(a.data, "cache")
    with open(os.path.join(a.data, "isolated_GSL_corpus.csv"), encoding="utf-8-sig") as f:
        videos = [r["Video"] for r in csv.DictReader(f) if r["Video"] not in CORRUPT]
    assert len(videos) == len(set(videos)) == 22631, len(videos)
    npz = {v["relative_path"]: v["npz"] for v in json.load(open(os.path.join(a.data, "manifest.json")))["videos"]}
    paths = [(os.path.join(a.data, "npz", npz[v + ".mp4"]),) for v in videos]
    xs, vs, meta, offset = [], [], [], 0
    with Pool(a.workers) as pool:
        for v, res in zip(videos, pool.imap(prep.process, paths, chunksize=32)):
            if res is None:
                raise SystemExit(f"no landmark file for {v}; cache not built")
            xy, valid, info = res
            meta.append(dict(uid=v, label=f"g{sign(v):03d}", split="all", signer=f"gsl:{signer(v):02d}", offset=offset,
                             length=len(xy), **info))
            xs.append(xy)
            vs.append(valid)
            offset += len(xy)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "gsl_xy.npy"), np.concatenate(xs))
    np.save(os.path.join(out, "gsl_valid.npy"), np.concatenate(vs))
    json.dump(meta, open(os.path.join(out, "gsl_meta.json"), "w"))
    print(len(meta), "clips written to", out)


if __name__ == "__main__":
    main()

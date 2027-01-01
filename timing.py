"""Model size and retrieval time on CPU (deployment setting: one query, no GPU).

    python timing.py --runs runs/S-G_u0_s0 runs/H-G_u0_Linfonce_X_s0 \
        --videos <dir with .mp4> --out analysis/timing.json

Stages, each timed separately (median over repeats, after warm-up):
  1. landmarks  MediaPipe Holistic (legacy solutions API, model_complexity=1),
                per video frame, on real sign videos (LSA64 by default)
  2. encode     landmarks -> embedding: 64-frame resampling, features, encoder
                and head, batch 1, with 1 and 4 CPU threads
  3. search     one query against a gallery of N embeddings with the model's
                own similarity (cosine / Euclidean / Poincare distance) and top-10
                selection; gallery embeddings are real AUTSL clips, cycled up to N
Gallery embeddings are computed once (not timed). Timings depend on the
machine and its load; the CPU model and thread counts are recorded.
MediaPipe 0.10.21 needs protobuf 4.25 (newer protobuf breaks its legacy
solutions API); run with PYTHONPATH pointing at a directory holding
protobuf==4.25.5 (pip install --target <dir> protobuf==4.25.5).
"""
import argparse
import glob
import json
import os
import platform
import statistics
import time

import numpy as np
import torch

from data import Bank, features, resample_indices
from model import RetrievalModel


def load(run):
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = RetrievalModel(cfg["arm"], alpha=cfg.get("alpha", 0.7), part_sep=cfg.get("part_sep", False),
                           late_joint_last=cfg.get("late_joint_last", False),
                           backbone=cfg.get("backbone", "transformer"), feat_drop=cfg.get("feat_drop", "none"),
                           init_c=cfg["init_c"], margin=cfg.get("margin", 0.0), loss=cfg.get("loss", "supcon"),
                           n_classes=0, dim=cfg.get("dim", 128))
    sd = {k: v for k, v in ck["model"].items() if not k.startswith(("head.proxies", "head.classifier"))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(("head.proxies", "head.classifier")) for k in missing), (missing, unexpected)
    return model.eval(), cfg


def n_params(m, exclude=("proxies", "classifier")):
    return sum(p.numel() for n, p in m.named_parameters() if not any(e in n for e in exclude))


def timed(fn, warm, reps):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return 1000 * statistics.median(t)


def clip_input(bank, i):
    xy, valid = bank.clip(i)
    t = resample_indices(len(xy), False, None)
    f, m = features(xy[t], valid[t])
    return torch.from_numpy(f)[None], torch.from_numpy(m)[None]


@torch.no_grad()
def time_model(run, bank, gallery_sizes, threads, reps):
    model, cfg = load(run)
    out = {"arm": cfg["arm"], "loss": cfg.get("loss", "supcon"), "part_sep": cfg.get("part_sep", False),
           "params_encoder": n_params(model.encoder), "params_head": n_params(model.head)}
    # gallery embeddings (not timed): real AUTSL clips, batched
    n_real = min(len(bank.meta), max(gallery_sizes))
    torch.set_num_threads(16)
    embs = []
    for s in range(0, n_real, 256):
        xs, ms = zip(*(clip_input(bank, i) for i in range(s, min(s + 256, n_real))))
        embs.append(model(torch.cat(xs), torch.cat(ms)))
    gal_all = torch.cat(embs)
    out["embedding_shape"] = list(gal_all.shape[1:])
    out["bytes_per_gallery_entry"] = int(gal_all[0].numel() * 4)
    rng = np.random.default_rng(0)
    q_ids = rng.choice(len(bank.meta), 50, replace=False)
    for th in threads:
        torch.set_num_threads(th)
        k = iter(range(10 ** 9))

        def enc():
            i = int(q_ids[next(k) % len(q_ids)])
            x, m = clip_input(bank, i)
            return model(x, m)
        out[f"encode_ms_{th}t"] = timed(enc, 10, reps)
        q = enc()
        for n in gallery_sizes:
            gal = gal_all[torch.arange(n) % len(gal_all)].contiguous()

            def search():
                return model.head.similarity(q, gal).topk(10, dim=1)
            out[f"search_ms_{th}t_{n}"] = timed(search, 5, reps)
    return out


def time_landmarks(videos, max_videos):
    import decord
    from mediapipe.python.solutions import holistic
    per_frame, frames = [], []
    with holistic.Holistic(static_image_mode=False, model_complexity=1) as h:
        for v in videos[:max_videos]:
            vr = decord.VideoReader(v)
            imgs = [vr[i].asnumpy() for i in range(len(vr))]
            h.process(imgs[0])  # warm-up
            t0 = time.perf_counter()
            for im in imgs:
                h.process(im)
            per_frame.append(1000 * (time.perf_counter() - t0) / len(imgs))
            frames.append(len(imgs))
            shape = imgs[0].shape
    return {"videos": len(per_frame), "frame_shape": list(shape), "frames_median": float(np.median(frames)),
            "ms_per_frame_median": float(np.median(per_frame)),
            "ms_per_clip_median": float(np.median([p * f for p, f in zip(per_frame, frames)]))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--videos", default=os.environ.get("LSA64_VIDEOS", "data/videos/LSA64"))
    ap.add_argument("--max-videos", type=int, default=20)
    ap.add_argument("--gallery", nargs="+", type=int, default=[1000, 10000, 100000])
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", default="analysis/timing.json")
    a = ap.parse_args()
    cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
    res = {"cpu": cpu[0] if cpu else platform.processor(), "torch": torch.__version__,
           "load_1min_at_start": os.getloadavg()[0], "models": {}}
    bank = Bank("autsl")
    for run in a.runs:
        res["models"][os.path.basename(run.rstrip("/"))] = time_model(run, bank, a.gallery, a.threads, a.reps)
        print(json.dumps(res["models"][os.path.basename(run.rstrip("/"))], indent=1))
    vids = sorted(glob.glob(os.path.join(a.videos, "**", "*.mp4"), recursive=True))
    vids = [vids[i] for i in np.random.default_rng(0).choice(len(vids), min(a.max_videos, len(vids)), replace=False)]
    res["landmarks"] = time_landmarks(vids, a.max_videos)
    res["load_1min_at_end"] = os.getloadavg()[0]
    print(json.dumps({k: v for k, v in res.items() if k != "models"}, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)

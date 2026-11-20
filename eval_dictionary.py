"""Dictionary search with new videos: frozen encoders, one-shot gallery.

Intended use: the gallery is a sign language dictionary (e.g. ISLRTC videos, one
per word) and the queries are clips recorded by other people. Both are first
turned into landmark NPZs with the extractor that produced every training and
target NPZ of this project (same code hash, same pinned versions):

    E=python    # an environment made from requirements-extract.txt
    X=extractor/historical_extractor.py
    $E $X manifest --input <video dir> --manifest <dir>/manifest.json
    $E $X run --manifest <dir>/manifest.json --output <dir>/npz --workers 2 --allow-login --limit 10
    # the historical extractor allows at most 10 videos outside a PBS job; for more, call
    # historical_extractor.extract_video directly as extractor/extract_landmarks.py does

Videos must be stored as <video dir>/<word>/<file>; the word is the folder name
(case and surrounding spaces ignored), so a query matches the gallery entry
with the same folder name. Then

    python eval_dictionary.py --gallery <gallery npz dir> --queries <query npz dir> \
        --runs runs/S-G_u0_s0 runs/S-G_u0_s1 runs/S-G_u0_s2 --out analysis/dictionary_eval.json

Landmarks go through prep.process (normalisation, trimming) and data.features
exactly as the cached datasets do. Each gloss is scored by its best gallery
clip and glosses are ranked (metrics.retrieve_gloss); queries whose word has no
gallery entry are reported and left out. Output: Hit@1/5/10 and MRR per run,
and mean +- SD over seeds for each configuration.

    --runs raw-all raw-hands   (names, not directories) score the learning-free raw-keypoint references.

    python eval_dictionary.py --selftest
checks the pipeline on LSA64 NPZs: embeddings computed from the NPZ files must
equal those computed from the training-time cache, and a one-clip-per-sign
gallery (signer 001) is searched with every other signer's clips.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from data import features, resample_indices
from metrics import retrieve_gloss
from occlusion import load_model
from prep import process

HERE = os.path.dirname(os.path.abspath(__file__))


def read_dir(npz_dir, label_fn=None):
    """-> list of (label, xy, valid, relative_path, uid)"""
    out = []
    for f in sorted(glob.glob(os.path.join(npz_dir, "**", "*.npz"), recursive=True)):
        z = np.load(f, allow_pickle=False)
        ident = json.loads(str(z["metadata_json"]))["identity"]["video"]
        rel = ident["relative_path"]
        r = process((f,))
        if r is None:
            continue
        xy, valid, _ = r
        # as data.Bank.clip: the cache stores float16, clips are read back as float32
        xy, valid = np.asarray(xy, dtype=np.float32), np.asarray(valid)
        lab = label_fn(rel) if label_fn else rel.split("/")[0].strip().lower()
        out.append((lab, xy, valid, rel, ident["uid"]))
    if not out:
        raise SystemExit(f"no NPZ files under {npz_dir}")
    return out


@torch.no_grad()
def embed(model, clips, batch=256):
    embs = []
    for s in range(0, len(clips), batch):
        xs, ms = [], []
        for _, xy, valid, *_ in clips[s:s + batch]:
            t = resample_indices(len(xy), False, None)
            f, m = features(xy[t], valid[t])
            xs.append(torch.from_numpy(f)), ms.append(torch.from_numpy(m))
        embs.append(model(torch.stack(xs).cuda(), torch.stack(ms).cuda()))
    return torch.cat(embs)


def search(run, gallery, queries):
    name = os.path.basename(run.rstrip("/"))
    if name.startswith("raw-"):  # learning-free reference of the paper (baseline_raw.py), e.g. raw-all, raw-hands
        from baseline_raw import RawBaseline
        model = RawBaseline(name[4:]).cuda().eval()
    else:
        model = load_model(run)
    G, Q = embed(model, gallery), embed(model, queries)
    words = sorted({c[0] for c in gallery})
    code = {w: i for i, w in enumerate(words)}
    keep = [i for i, c in enumerate(queries) if c[0] in code]
    g_lab = np.array([code[c[0]] for c in gallery])
    q_lab = np.array([code[queries[i][0]] for i in keep])
    r = retrieve_gloss(model.head.similarity, Q[keep], G, q_lab, g_lab)
    assert r["valid"].all()
    rank = 1 / r["rr"]  # gloss rank (1 + number of glosses scored strictly higher)
    return {"hit@1": float((rank <= 1).mean() * 100), "hit@5": float((rank <= 5).mean() * 100),
            "hit@10": float((rank <= 10).mean() * 100), "mrr": float((1 / rank).mean()),
            "n_queries": len(keep), "n_gallery_words": len(words)}


def summarise(per_run):
    """mean +- SD over seeds, separately for each configuration (run name without its _s<seed> suffix)"""
    import re
    keys = ("hit@1", "hit@5", "hit@10", "mrr")
    groups = {}
    for name, r in per_run.items():
        groups.setdefault(re.sub(r"_s\d+$", "", name), []).append(r)
    return {g: {k: {"mean": float(np.mean([r[k] for r in rs])),
                    "sd": float(np.std([r[k] for r in rs], ddof=1)) if len(rs) > 1 else 0.0, "n_seeds": len(rs)}
                for k in keys} for g, rs in groups.items()}


def selftest(runs):
    from data import Bank
    from evaluate import POPULATIONS
    from prep import DATASETS
    root = DATASETS["lsa64"]
    clips = read_dir(root, label_fn=lambda rel: rel.split("/")[-1].split("_")[0])
    signer = {c[3]: c[3].split("/")[-1].split("_")[1] for c in clips}
    # 1) parity with the training-time cache: same clips, same embeddings
    bname, keep = POPULATIONS["lsa64"]
    b = Bank(bname)
    by_uid = {m["uid"]: i for i, m in enumerate(b.meta)}
    probe = clips[:64]
    ids = [by_uid[c[4]] for c in probe]
    cached = [(None, *b.clip(i), None, None) for i in ids]
    model = load_model(runs[0])
    d = (embed(model, probe) - embed(model, cached)).abs().max().item()
    print(f"parity NPZ->embedding vs cache->embedding, 64 clips: max |diff| {d:.2e}")
    assert d < 1e-5, "NPZ pipeline differs from the training-time cache"
    # 2) one-shot dictionary: signer 001's first repetition of each sign is the entry
    gallery, seen = [], set()
    for c in clips:
        if signer[c[3]] == "001" and c[0] not in seen:
            gallery.append(c), seen.add(c[0])
    queries = [c for c in clips if signer[c[3]] != "001"]
    return gallery, queries


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery")
    ap.add_argument("--queries")
    ap.add_argument("--runs", nargs="+", default=[os.path.join(HERE, "runs", f"S-G_u0_s{s}") for s in range(3)])
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        gallery, queries = selftest(a.runs)
    else:
        gallery, queries = read_dir(a.gallery), read_dir(a.queries)
    gw = {c[0] for c in gallery}
    missing = sorted({c[0] for c in queries} - gw)
    print(f"gallery: {len(gallery)} clips, {len(gw)} words; queries: {len(queries)} clips; "
          f"query words without a gallery entry (left out): {missing[:20]}{' ...' if len(missing) > 20 else ''}")
    per_run = {os.path.basename(r.rstrip("/")): search(r, gallery, queries) for r in a.runs}
    for k, v in per_run.items():
        print(k, {x: round(y, 2) if isinstance(y, float) else y for x, y in v.items()})
    res = {"per_run": per_run, "summary": summarise(per_run), "missing_words": missing}
    for g, v in res["summary"].items():
        print(f"{g} (mean ± SD over {v['hit@1']['n_seeds']} seeds):", {k: f"{x['mean']:.2f} ± {x['sd']:.2f}" for k, x in v.items()})
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)

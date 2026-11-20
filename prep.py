"""Build a normalized keypoint cache for each dataset.

For every clip in a dataset's index.json:
  * keep 55 joints: left hand (21), right hand (21), upper body (13),
  * convert MediaPipe image-normalized coords to pixel aspect,
  * center on the clip-median shoulder midpoint and scale by the
    clip-median shoulder width,
  * trim leading/trailing frames where neither hand is detected,
  * zero missing joints and keep a validity mask.

Output (per dataset, in cache/):
  <name>_xy.npy     float16 [total_frames, 55, 2]
  <name>_valid.npy  bool    [total_frames, 55]
  <name>_meta.json  list of clips with offset/length/label/split/signer

Usage: python prep.py [--datasets asl autsl slovo include] [--workers 24]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from paths import INCLUDE_SPLIT, LANDMARKS  # noqa: E402
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

# landmark archives (extractor/extract_landmarks.py output), one folder per dataset under paths.LANDMARKS
DATASETS = {k: os.path.join(LANDMARKS, v) for k, v in {
    "asl": "asl-citizen-mediapipe-npz",
    "autsl": "autsl-mediapipe-npz",
    "slovo": "slovo-mediapipe-npz",
    "include": "include-mediapipe-npz",
    "lsa64": "lsa64-mediapipe-npz",
    "wlpsl": "wlpsl-mediapipe-npz",
    "ssl": "ssl-mediapipe-npz",
    "fdmse": "fdmse-mediapipe-npz",
}.items()}

# MediaPipe pose landmarks kept (offset 42 in the NPZ):
# nose, L/R eye, L/R ear, mouth L/R, L/R shoulder, L/R elbow, L/R wrist
BODY_POSE = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
JOINTS = list(range(42)) + [42 + i for i in BODY_POSE]
L_SHOULDER, R_SHOULDER = 42 + 7, 42 + 8  # positions within JOINTS
BODY_VIS_THR = 0.3
TRIM_MARGIN = 2


def clip_info(name, entry):
    """Label, split and signer for one index entry."""
    if name == "asl":
        f = entry["fields"]
        return f["Gloss"], entry["split"], f["Participant ID"]
    if name == "autsl":
        return str(entry["label"]), entry["split"], str(entry["signer_id"])
    if name == "slovo":
        return entry["label"], entry["split"], entry["signer_id"]
    if name == "fdmse":  # official signer-disjoint split kept for reference; evaluation uses all clips
        return entry["label"], entry["official_split"], entry["signer_id"]
    if name in ("lsa64", "wlpsl", "ssl"):  # only lsa64 has signer IDs
        return entry["label"], "all", entry["signer_id"]
    return entry["class_key"], "all", None


def process(args):
    path, = args
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["metadata_json"]))
    w, h = float(meta["width"]), float(meta["height"])
    xy = z["coordinates"][:, JOINTS, :2].astype(np.float64)
    valid = z["valid"][:, JOINTS].copy()
    conf = z["confidence"][:, JOINTS]
    valid[:, 42:] &= conf[:, 42:] > BODY_VIS_THR
    valid &= np.isfinite(xy).all(-1)
    xy = np.nan_to_num(xy) * np.array([w, h])

    hands = valid[:, :42].any(1)
    if hands.any():
        idx = np.flatnonzero(hands)
        lo = max(idx[0] - TRIM_MARGIN, 0)
        hi = min(idx[-1] + TRIM_MARGIN + 1, len(xy))
        xy, valid = xy[lo:hi], valid[lo:hi]

    sh = valid[:, L_SHOULDER] & valid[:, R_SHOULDER]
    fallback = not sh.any()
    if not fallback:
        mid = (xy[sh, L_SHOULDER] + xy[sh, R_SHOULDER]) / 2
        width = np.linalg.norm(xy[sh, L_SHOULDER] - xy[sh, R_SHOULDER], axis=-1)
        center, scale = np.median(mid, 0), np.median(width)
        tilt = np.median(np.abs(xy[sh, L_SHOULDER, 1] - xy[sh, R_SHOULDER, 1]) / np.maximum(width, 1e-6))
    else:
        pts = xy[valid] if valid.any() else np.zeros((1, 2))
        center, scale, tilt = pts.mean(0), max(pts.std(0).mean(), 1.0), np.nan
    fallback = fallback or scale < 1.0
    scale = max(scale, 1.0)

    out = (xy - center) / scale
    out[~valid] = 0.0
    return out.astype(np.float16), valid, {"fallback": bool(fallback), "tilt": float(tilt)}


def build(name, workers):
    folder = os.path.join(ROOT, DATASETS[name])
    entries = json.load(open(os.path.join(folder, "index.json")))["videos"]
    paths = [(os.path.join(folder, e["npz"]),) for e in entries]
    xs, vs, meta, offset, missing = [], [], [], 0, 0
    with Pool(workers) as pool:
        for e, res in zip(entries, pool.imap(process, paths, chunksize=64)):
            if res is None:
                missing += 1
                continue
            xy, valid, info = res
            label, split, signer = clip_info(name, e)
            meta.append({"uid": e["uid"], "label": label, "split": split, "signer": signer,
                         "offset": offset, "length": len(xy), **info})
            xs.append(xy)
            vs.append(valid)
            offset += len(xy)
    os.makedirs(CACHE, exist_ok=True)
    np.save(os.path.join(CACHE, f"{name}_xy.npy"), np.concatenate(xs))
    np.save(os.path.join(CACHE, f"{name}_valid.npy"), np.concatenate(vs))
    json.dump(meta, open(os.path.join(CACHE, f"{name}_meta.json"), "w"))
    lengths = np.array([m["length"] for m in meta])
    tilts = np.array([m["tilt"] for m in meta])
    print(f"{name}: {len(meta)} clips, {missing} missing, frames median {np.median(lengths):.0f} "
          f"[{lengths.min()}, {lengths.max()}], fallback {sum(m['fallback'] for m in meta)}, "
          f"shoulder tilt median {np.nanmedian(tilts):.3f}", flush=True)




def apply_include_split():
    """Attach the signer-disjoint gallery/query split (S03, S09 held out as
    queries) to the INCLUDE cache metadata, matching clips by video path."""
    import csv
    index = json.load(open(os.path.join(ROOT, DATASETS["include"], "index.json")))["videos"]
    rel_by_uid = {e["uid"]: e["relative_path"] for e in index}
    assign = {}
    for split in ("gallery", "query"):
        with open(os.path.join(INCLUDE_SPLIT, f"{split}_manifest.csv")) as f:
            for row in csv.DictReader(f):
                rel = row["video_path"].split("/INCLUDE/", 1)[1]
                assign[rel] = (split, row["signer_id"], row["lexical_id"])
    path = os.path.join(CACHE, "include_meta.json")
    meta = json.load(open(path))
    matched = 0
    for m in meta:
        hit = assign.get(rel_by_uid[m["uid"]])
        if hit:
            m["split"], m["signer"], m["lexical_id"] = hit
            matched += 1
        else:
            m["split"], m["signer"] = "unassigned", None
    json.dump(meta, open(path, "w"))
    print(f"include split: matched {matched}/{len(assign)} manifest rows; "
          f"{len(meta) - matched} cache clips unassigned", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    for n in a.datasets:
        build(n, a.workers)
    if "include" in a.datasets:
        apply_include_split()


"""Landmark extraction for one released dataset index, with the extractor that produced every archive of the study.

    python extractor/extract_landmarks.py --dataset autsl --videos /path/to/AUTSL --workers 8 [--limit 10]

--dataset is one of asl, autsl, slovo, include, lsa64, wlpsl, ssl, fdmse. The script reads
data/index/<dataset>.json.gz (clip list with labels, signers and splits), checks that every video exists under
--videos at its relative path, writes <landmarks>/<folder>/index.json (the layout prep.py reads; <landmarks> is
paths.LANDMARKS) and runs historical_extractor.extract_video unchanged for every clip: MediaPipe Holistic 0.10.18
with the settings of data/preprocessing.json, in an environment made from requirements-extract.txt. Existing
valid NPZs are skipped, so an interrupted run can be resumed; failures are logged, never replaced.

--hdrtol: second pass with the header-tolerant variant, for clips the first pass rejected only because the
container frame count disagrees with the decoded count (needs ffprobe; only clips still without an NPZ).
"""
import argparse
import concurrent.futures
import gzip
import importlib
import json
import multiprocessing
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from prep import DATASETS  # noqa: E402

extractor = importlib.import_module("historical_extractor_hdrtol" if "--hdrtol" in sys.argv else "historical_extractor")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--videos", required=True, type=Path, help="root of the dataset's video release")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="extract only the first N clips (smoke test)")
    ap.add_argument("--hdrtol", action="store_true")
    a = ap.parse_args()
    index = json.loads(gzip.open(REPO / "data" / "index" / f"{a.dataset}.json.gz").read())
    videos, out = a.videos.resolve(), Path(DATASETS[a.dataset])
    rows, absent = [], []
    for v in index["videos"]:
        src = videos / v["relative_path"]
        if src.is_file():
            rows.append({**v, "source": extractor.signature(src)})
        else:
            absent.append(v["relative_path"])
    if absent:
        raise SystemExit(f"{len(absent)} of {len(index['videos'])} clips not found under {videos}, e.g. {absent[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    extractor.atomic_json(out / "index.json", {**index, "input_root": str(videos), "videos": rows})
    todo = rows[: a.limit] if a.limit else rows
    if a.hdrtol:
        todo = [r for r in todo if not (out / r["npz"]).exists()]
    config = extractor.provenance()
    tasks = [(r, str(videos), str(out), config) for r in todo]
    (out / "logs").mkdir(exist_ok=True)
    log = out / "logs" / ("extract_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".jsonl")
    counts, start = Counter(), time.monotonic()
    with log.open("x") as stream, concurrent.futures.ProcessPoolExecutor(
            max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=extractor.init_worker) as pool:
        for i, r in enumerate(pool.map(extractor.extract_video, tasks, chunksize=1), 1):
            counts[r["status"]] += 1
            stream.write(json.dumps(r) + "\n")
            stream.flush()
            if i % 100 == 0 or i == len(tasks):
                print(json.dumps({"done": i, "total": len(tasks), "counts": dict(counts),
                                  "elapsed_s": round(time.monotonic() - start)}), flush=True)
    if counts["error"]:
        raise SystemExit(f"{counts['error']} extraction errors (see {log}); rerun, or try --hdrtol for frame-count "
                         "mismatches")


if __name__ == "__main__":
    main()

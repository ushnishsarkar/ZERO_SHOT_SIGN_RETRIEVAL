"""Landmarks of the SL-ReDu isolated GSL videos, with the extractor used for every other dataset of the study.

    python slredu/extract.py [--data data/slredu] [--workers 16] [--limit 10]

Needs the environment of requirements-extract.txt and the videos under <data>/videos/Glosses_videos. Writes <data>/npz,
<data>/manifest.json and a log. Valid archives are skipped, so an interrupted run can be resumed; errors are recorded,
never replaced. The corrupt clip (common.CORRUPT) must not be in the videos folder.
"""
import argparse
import concurrent.futures
import importlib
import json
import multiprocessing
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "extractor"))
extractor = importlib.import_module("historical_extractor")


def one(task):
    row, root, out, config = task
    p = Path(out) / row["npz"]
    if p.exists():
        extractor.validate_npz(p, {"video": row, "input_root": root, "extractor": config})
        return {"uid": row["uid"], "status": "skipped"}
    return extractor.extract_video(task)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO / "data" / "slredu")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (check)")
    a = ap.parse_args()
    config, man, out = extractor.provenance(), a.data / "manifest.json", a.data / "npz"
    extractor.build_manifest(SimpleNamespace(input=a.data / "videos" / "Glosses_videos", manifest=man,
                                             metadata_csv=None, video_column="Video"))
    m = json.loads(man.read_text())
    out.mkdir(exist_ok=True)
    tasks = [(r, m["input_root"], str(out), config) for r in (m["videos"][:a.limit] if a.limit else m["videos"])]
    counts = Counter()
    log = a.data / ("extraction_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".jsonl")
    with log.open("x") as stream, concurrent.futures.ProcessPoolExecutor(
            max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=extractor.init_worker) as pool:
        for i, r in enumerate(pool.map(one, tasks, chunksize=1), 1):
            counts[r["status"]] += 1
            stream.write(json.dumps(r) + "\n")
            stream.flush()
            if i % 500 == 0 or i == len(tasks):
                print(i, "of", len(tasks), dict(counts), flush=True)
    if counts["error"]:
        raise SystemExit(f"{counts['error']} extraction errors (see {log})")


if __name__ == "__main__":
    main()

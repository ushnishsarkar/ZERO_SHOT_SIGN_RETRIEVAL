"""Landmark extraction for FDMSE-ISL300 (front view), pinned extractor, local cores.

    E=python    # an environment made from requirements-extract.txt
    $E extract_fdmse.py --data-dir data/fdmse300 --workers 24 [--limit 10]

Same driver as extract_cislr.py: the manifest comes from the extractor's own build_manifest
(input <data-dir>/front, i.e. <signer>/<file>.mp4 symlinks to FDMSE-ISL300/data_300/<signer>/front),
and every video goes through historical_extractor.extract_video unchanged. Output:
<data-dir>/front_npz plus front_manifest.json, a JSONL log and extraction_summary.json.
Existing NPZs are validated and skipped, so the run can be resumed. Errors are recorded, never replaced.
Afterwards --index writes front_npz/index.json (manifest + word, signer, official split from
metadata_300.csv) in the layout prep.py reads.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import importlib
import json
import multiprocessing
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent / "extractor"))
MODULE = "historical_extractor_hdrtol" if "--hdrtol" in sys.argv else "historical_extractor"
extractor = importlib.import_module(MODULE)
METADATA = Path(__import__("os").environ.get("FDMSE_METADATA", "FDMSE-ISL300/metadata_300.csv"))


def one(task):
    row, root, out, config = task
    p = Path(out) / row["npz"]
    if p.exists():
        extractor.validate_npz(p, {"video": row, "input_root": root, "extractor": config})
        return {"uid": row["uid"], "status": "skipped"}
    return extractor.extract_video(task)


def write_index(data_dir):
    man = json.loads((data_dir / "front_manifest.json").read_text())
    meta = {r["video_name"]: r for r in csv.DictReader(METADATA.open()) if r["video_dir"].endswith("/front")}
    out = data_dir / "front_npz"
    videos, missing = [], 0
    for v in man["videos"]:
        r = meta[Path(v["relative_path"]).name]
        assert r["subject_id"] == v["relative_path"].split("/")[0]
        if not (out / v["npz"]).exists():
            missing += 1
        videos.append({**v, "label": r["word"], "signer_id": "fdmse:" + r["subject_id"],
                       "official_split": r["split"]})
    assert len(videos) == len(meta), (len(videos), len(meta))
    extractor.atomic_json(out / "index.json", {
        "schema": man["schema"], "input_root": man["input_root"], "count": len(videos),
        "dataset": "FDMSE-ISL300 (front view)", "videos": videos, "signer_ids_available": True,
        "signer_count": len({v["signer_id"] for v in videos}), "metadata_csv": str(METADATA)})
    print({"index": len(videos), "without_npz": missing})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hdrtol", action="store_true", help="header-tolerant variant, only videos without an NPZ")
    ap.add_argument("--index", action="store_true", help="only write front_npz/index.json")
    a = ap.parse_args()
    if a.index:
        return write_index(a.data_dir)
    config = extractor.provenance()
    man = a.data_dir / "front_manifest.json"
    extractor.build_manifest(SimpleNamespace(input=a.data_dir / "front", manifest=man,
                                             metadata_csv=None, video_column="Video file"))
    m = json.loads(man.read_text())
    out = a.data_dir / "front_npz"
    out.mkdir(exist_ok=True)
    rows = m["videos"][: a.limit] if a.limit else m["videos"]
    if a.hdrtol:
        rows = [r for r in rows if not (out / r["npz"]).exists()]
    tasks = [(r, m["input_root"], str(out), config) for r in rows]
    extractor.atomic_json(a.data_dir / f"extractor_provenance{'_hdrtol' if a.hdrtol else ''}.json", {
        "extractor": config, "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_executable": sys.executable, "command": sys.argv,
        "created_utc": datetime.now(timezone.utc).isoformat()})
    counts, start = Counter(), time.monotonic()
    log = a.data_dir / ("extraction_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".jsonl")
    with log.open("x") as stream, concurrent.futures.ProcessPoolExecutor(
            max_workers=a.workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=extractor.init_worker) as pool:
        for i, r in enumerate(pool.map(one, tasks, chunksize=1), 1):
            counts[r["status"]] += 1
            stream.write(json.dumps(r) + "\n")
            stream.flush()
            if i % 100 == 0 or i == len(tasks):
                print(json.dumps({"done": i, "total": len(tasks), "counts": dict(counts),
                                  "elapsed_s": round(time.monotonic() - start)}), flush=True)
    extractor.atomic_json(a.data_dir / f"extraction_summary{'_hdrtol' if a.hdrtol else ''}.json",
                          {"total": len(tasks), "counts": dict(counts), "log": str(log),
                           "elapsed_seconds": time.monotonic() - start})
    if counts["error"]:
        raise SystemExit(f"{counts['error']} extraction errors (see {log})")


if __name__ == "__main__":
    main()

"""Landmark extraction for the CISLR gallery and queries (pinned extractor, local cores).

    E=python    # an environment made from requirements-extract.txt
    $E extract_cislr.py --eval-dir data/cislr/eval --workers 16 [--limit 10]

Same pattern as stage1_approved_20261023/.../prepare_sealed_keypoints.py, which
produced the LSA64 / SSL / WLPSL NPZs on this machine: manifests come from the
extractor's own build_manifest (input <eval-dir>/{gallery,queries}, i.e.
<gloss>/<uid>.mp4 symlinks from prep_cislr.py), and every video goes through
historical_extractor.extract_video unchanged. Output: <eval-dir>/{gallery,queries}_npz
plus manifests, a JSONL log and extraction_summary.json. Existing NPZs are validated
and skipped, so the run can be resumed. Errors are recorded, never replaced.
"""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import importlib  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "extractor"))
# --hdrtol: second pass for videos the original rejected only because the container frame count disagrees with
# the decoded count; historical_extractor_hdrtol.py accepts that when ffprobe decodes the same number of frames.
MODULE = "historical_extractor_hdrtol" if "--hdrtol" in sys.argv else "historical_extractor"
extractor = importlib.import_module(MODULE)


def one(task):
    row, root, out, config = task
    p = Path(out) / row["npz"]
    if p.exists():
        extractor.validate_npz(p, {"video": row, "input_root": root, "extractor": config})
        return {"uid": row["uid"], "status": "skipped"}
    return extractor.extract_video(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hdrtol", action="store_true", help="header-tolerant variant, only videos without an NPZ")
    a = ap.parse_args()
    config = extractor.provenance()
    tasks = []
    for part in ("gallery", "queries"):
        man = a.eval_dir / f"{part}_manifest.json"
        extractor.build_manifest(SimpleNamespace(input=a.eval_dir / part, manifest=man,
                                                 metadata_csv=None, video_column="Video file"))
        m = json.loads(man.read_text())
        out = a.eval_dir / f"{part}_npz"
        out.mkdir(exist_ok=True)
        rows = m["videos"][: a.limit] if a.limit else m["videos"]
        if a.hdrtol:
            rows = [r for r in rows if not (out / r["npz"]).exists()]
        tasks += [(r, m["input_root"], str(out), config) for r in rows]
    extractor.atomic_json(a.eval_dir / f"extractor_provenance{'_hdrtol' if a.hdrtol else ''}.json", {
        "extractor": config, "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_executable": sys.executable, "command": sys.argv,
        "created_utc": datetime.now(timezone.utc).isoformat()})
    counts, start = Counter(), time.monotonic()
    log = a.eval_dir / ("extraction_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".jsonl")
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
    extractor.atomic_json(a.eval_dir / f"extraction_summary{'_hdrtol' if a.hdrtol else ''}.json",
                          {"total": len(tasks), "counts": dict(counts), "log": str(log),
                           "elapsed_seconds": time.monotonic() - start})
    if counts["error"]:
        raise SystemExit(f"{counts['error']} extraction errors (see {log})")


if __name__ == "__main__":
    main()

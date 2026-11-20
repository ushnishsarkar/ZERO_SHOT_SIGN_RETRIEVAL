"""ASL Citizen: whole-video Holistic extraction with restartable PBS shards.

header-tolerant variant (see extract_video); otherwise identical to historical_extractor.py."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import sys
import tempfile
import time
import zipfile
from concurrent import futures
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

SCHEMA = 1
EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
PINS = {
    "mediapipe": "0.10.18",
    "numpy": "1.26.4",
    "opencv-contrib-python": "4.11.0.86",
    "protobuf": "4.25.3",
}
SETTINGS = {
    "static_image_mode": False,
    "model_complexity": 1,
    "smooth_landmarks": True,
    "enable_segmentation": False,
    "refine_face_landmarks": False,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}
CONVENTIONS = {
    "order": "left_hand[0:21],right_hand[21:42],pose[42:75]",
    "confidence": "hands: binary returned-landmark presence; pose: visibility",
    "coordinates": "native MediaPipe normalized image x/y and part-relative z; not a common metric 3D space",
    "missing": "all xyz NaN, confidence=0, valid=False; no imputation or visibility threshold",
}
_model = None
_names = None


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def signature(path):
    stat = Path(path).stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def provenance():
    versions = {name: importlib.metadata.version(name) for name in PINS}
    if versions != PINS:
        raise RuntimeError(
            f"Environment differs from tested requirements: {versions}; expected {PINS}"
        )
    return {
        "schema": SCHEMA,
        "settings": SETTINGS,
        "conventions": CONVENTIONS,
        "versions": versions,
        "python": platform.python_version(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def build_manifest(args):
    root = args.input.resolve()
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    if any(root.glob("*.archive")):
        raise ValueError("Download/extraction is incomplete: .archive still present")
    videos = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())
    if not videos:
        raise ValueError("No videos found")
    basenames = {}
    for path in videos:
        if path.name in basenames:
            raise ValueError(f"Ambiguous video basename for metadata join: {path.name}")
        basenames[path.name] = path
    metadata = {}
    tables = args.metadata_csv or sorted(root.rglob("*.csv"))
    used_tables = []
    for table in tables:
        with table.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if args.video_column not in (reader.fieldnames or []):
                if args.metadata_csv:
                    raise ValueError(f"{table} has no column {args.video_column!r}")
                continue
            used_tables.append(str(table))
            for record in reader:
                name = Path(record[args.video_column]).name
                if name not in basenames:
                    raise ValueError(f"Metadata references absent video: {name}")
                if name in metadata:
                    raise ValueError(f"Duplicate metadata/split entry: {name}")
                metadata[name] = {"split": table.stem, "fields": record}
    if metadata and len(metadata) != len(videos):
        raise ValueError(f"Metadata covers {len(metadata)} of {len(videos)} videos")
    rows = []
    for index, path in enumerate(videos):
        relative = path.relative_to(root).as_posix()
        uid = hashlib.sha256(relative.encode()).hexdigest()
        rows.append(
            {
                "index": index,
                "video_id": path.stem,
                "uid": uid,
                "relative_path": relative,
                "source": signature(path),
                "npz": f"{uid[:2]}/{uid}.npz",
                **metadata.get(path.name, {}),
            }
        )
    manifest = {
        "schema": SCHEMA,
        "input_root": str(root),
        "metadata_tables": used_tables,
        "count": len(rows),
        "videos": rows,
    }
    if args.manifest.exists():
        if json.loads(args.manifest.read_text()) != manifest:
            raise ValueError("Existing manifest differs; use a new filename to preserve indexing")
    else:
        atomic_json(args.manifest, manifest)
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "videos": len(rows),
                "metadata_matched": len(metadata),
                "metadata_tables": used_tables,
            }
        ),
        flush=True,
    )


def init_worker():
    global _model, _names
    import cv2
    import mediapipe as mp

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    _model = mp.solutions.holistic.Holistic(**SETTINGS)
    hands = [p.name for p in mp.solutions.hands.HandLandmark]
    _names = np.asarray(
        ["left_" + n for n in hands]
        + ["right_" + n for n in hands]
        + ["pose_" + p.name for p in mp.solutions.pose.PoseLandmark]
    )


def landmarks(result):
    xyz = np.full((75, 3), np.nan, dtype=np.float32)
    confidence = np.zeros(75, dtype=np.float32)
    valid = np.zeros(75, dtype=bool)
    for name, start, count in (
        ("left_hand_landmarks", 0, 21),
        ("right_hand_landmarks", 21, 21),
        ("pose_landmarks", 42, 33),
    ):
        part = getattr(result, name, None)
        if part is None:
            continue
        if len(part.landmark) != count:
            raise ValueError(f"Unexpected landmark count: {name}")
        for offset, point in enumerate(part.landmark):
            values = (point.x, point.y, point.z)
            score = point.visibility if start == 42 else 1.0
            if np.isfinite(values).all() and np.isfinite(score):
                idx = start + offset
                xyz[idx] = values
                confidence[idx] = np.clip(score, 0, 1)
                valid[idx] = True
    return xyz, confidence, valid


def validate_npz(path, expected=None):
    with np.load(path, allow_pickle=False) as data:
        xyz, conf, valid = data["coordinates"], data["confidence"], data["valid"]
        length = len(xyz)
        if (
            length == 0
            or xyz.shape != (length, 75, 3)
            or conf.shape != (length, 75)
            or valid.shape != conf.shape
        ):
            raise ValueError("Invalid NPZ shapes")
        if xyz.dtype != np.float32 or conf.dtype != np.float32 or valid.dtype != bool:
            raise ValueError("Invalid NPZ dtypes")
        if not np.isnan(xyz[~valid]).all() or not (conf[~valid] == 0).all():
            raise ValueError("Missing landmark contract violated")
        if (
            not np.isfinite(xyz[valid]).all()
            or not np.isfinite(conf).all()
            or not ((conf >= 0) & (conf <= 1)).all()
        ):
            raise ValueError("Invalid coordinates/confidence")
        if not np.isin(conf[:, :42], [0, 1]).all():
            raise ValueError("Hand confidence must be binary presence")
        if not np.array_equal(data["frame_index"], np.arange(length)):
            raise ValueError("Frame indexing mismatch")
        if data["timestamp_ms"].shape != (length,) or data["landmark_names"].shape != (75,):
            raise ValueError("Invalid timestamps/landmark names")
        times = data["timestamp_ms"]
        if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            raise ValueError("Timestamps must be finite and increasing")
        meta = json.loads(str(data["metadata_json"].item()))
        if meta["frame_count"] != length:
            raise ValueError("Frame count mismatch")
        if expected is not None and meta["identity"] != expected:
            raise ValueError("Source/configuration mismatch")
        return {"frames": length, "missing_fraction": float((~valid).mean()), "metadata": meta}


def extract_video(task):
    import cv2

    row, root, output_root, config = task
    source = Path(root) / row["relative_path"]
    output = Path(output_root) / row["npz"]
    identity = {"video": row, "input_root": str(root), "extractor": config}
    start = time.monotonic()
    result = {
        "index": row["index"],
        "uid": row["uid"],
        "video_id": row["video_id"],
        "npz": row["npz"],
        "worker_pid": os.getpid(),
        "started_at": time.time(),
    }
    cap, temporary = None, None
    try:
        if signature(source) != row["source"]:
            raise ValueError("Source changed since manifest creation")
        if output.exists():
            try:
                checked = validate_npz(output, identity)
                return {**result, "status": "skipped", "frames": checked["frames"]}
            except (ValueError, OSError, KeyError, EOFError, zipfile.BadZipFile):
                pass
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        _model.reset()
        coordinates, confidences, masks, timestamps = [], [], [], []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamps.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            xyz, conf, valid = landmarks(_model.process(rgb))
            coordinates.append(xyz)
            confidences.append(conf)
            masks.append(valid)
        total = len(coordinates)
        if total == 0:
            raise ValueError("Video contains no decodable frames")
        if expected_frames > 0 and total != expected_frames:
            # Variant of historical_extractor.py (only change): a container frame count that disagrees with
            # the decoded count is accepted when an independent decoder (ffprobe -count_frames) decodes
            # exactly the same number of frames, i.e. the header is wrong, not the decode.
            import subprocess

            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                 "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(source)],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            if not probe.isdigit() or int(probe) != total:
                raise ValueError(
                    f"Decode/frame-count mismatch: decoded {total}, container reports {expected_frames}, "
                    f"ffprobe decodes {probe}"
                )
        if signature(source) != row["source"]:
            raise ValueError("Source changed during processing")
        times = np.asarray(timestamps, dtype=np.float64)
        timestamp_source = "opencv_presentation_time"
        if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Neither usable timestamps nor valid FPS")
            times = np.arange(total, dtype=np.float64) * (1000 / fps)
            timestamp_source = "nominal_fps_fallback_not_verified_PTS"
        meta = {
            "identity": identity,
            "frame_count": total,
            "container_frame_count": expected_frames,
            "fps": fps if np.isfinite(fps) else None,
            "width": width,
            "height": height,
            "timestamp_source": timestamp_source,
            "elapsed_seconds": time.monotonic() - start,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=output.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(
                stream,
                coordinates=np.stack(coordinates),
                confidence=np.stack(confidences),
                valid=np.stack(masks),
                frame_index=np.arange(total, dtype=np.int64),
                timestamp_ms=times,
                landmark_names=_names,
                metadata_json=np.asarray(json.dumps(meta, allow_nan=False)),
            )
        checked = validate_npz(temporary, identity)
        os.replace(temporary, output)
        return {
            **result,
            "status": "ok",
            "frames": total,
            "seconds": time.monotonic() - start,
            "bytes": output.stat().st_size,
            "missing_fraction": checked["missing_fraction"],
            "finished_at": time.time(),
        }
    except Exception as exc:  # noqa: BLE001 - isolate failures to individual videos.
        return {**result, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if cap is not None:
            cap.release()
        if temporary:
            Path(temporary).unlink(missing_ok=True)


def run(args):
    import fcntl

    if not os.environ.get("PBS_JOBID") and not args.allow_login:
        raise ValueError("Use PBS for bulk extraction; --allow-login is only for small smoke tests")
    if args.workers < 1 or args.shards < 1 or not 0 <= args.shard < args.shards:
        raise ValueError("Invalid worker/shard counts")
    if args.limit < 0:
        raise ValueError("Limit must be nonnegative")
    available = len(os.sched_getaffinity(0))
    if os.environ.get("PBS_NCPUS"):
        available = min(available, int(os.environ["PBS_NCPUS"]))
    if args.workers > available:
        raise ValueError(
            f"Requested {args.workers} workers, only {available} allocated/visible CPUs"
        )
    if (
        args.allow_login
        and not os.environ.get("PBS_JOBID")
        and (not args.limit or args.limit > 10 or args.workers > 2)
    ):
        raise ValueError("Login smoke tests are limited to 10 videos and 2 workers")
    config = provenance()
    manifest = json.loads(args.manifest.read_text())
    if manifest["schema"] != SCHEMA or manifest["count"] != len(manifest["videos"]):
        raise ValueError("Invalid manifest schema/count")
    selected = [row for row in manifest["videos"] if row["index"] % args.shards == args.shard]
    if args.limit:
        selected = selected[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    # Shared root lock allows disjoint shards but rejects a changed partition/config.
    run_identity = {
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "shards": args.shards,
        "extractor": config,
    }
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = args.output / "run.json"
        if marker.exists() and json.loads(marker.read_text()) != run_identity:
            raise ValueError(
                "Output belongs to a different manifest/configuration/shard count; use a new output directory"
            )
        atomic_json(marker, run_identity)
    logs = args.output / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / f"shard-{args.shard:04d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        counts = {"ok": 0, "skipped": 0, "error": 0}
        started = time.monotonic()
        stamp = time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
        logpath = logs / f"shard-{args.shard:04d}-{stamp}.jsonl"
        with (
            logpath.open("x") as log,
            futures.ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=init_worker,
            ) as pool,
        ):
            rows = iter(selected)
            pending = {}

            def submit_one():
                row = next(rows, None)
                if row is not None:
                    pending[
                        pool.submit(
                            extract_video, (row, manifest["input_root"], str(args.output), config)
                        )
                    ] = row

            for _ in range(args.workers * 2):
                submit_one()
            while pending:
                done, _ = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    result = future.result()
                    counts[result["status"]] += 1
                    log.write(json.dumps(result) + "\n")
                    log.flush()
                    print(json.dumps(result), flush=True)
                    submit_one()
        summary = {
            "counts": counts,
            "selected": len(selected),
            "workers": args.workers,
            "elapsed_seconds": time.monotonic() - started,
            "log": str(logpath),
        }
        atomic_json(logs / f"summary-{args.shard:04d}-{stamp}.json", summary)
        print(json.dumps(summary), flush=True)
        return int(counts["error"] > 0)


def check_environment(args):
    import cv2

    config = provenance()
    init_worker()
    try:
        for _ in range(2):
            xyz, conf, valid = landmarks(_model.process(np.zeros((256, 256, 3), dtype=np.uint8)))
            if valid.any() or not np.isnan(xyz).all() or conf.any():
                raise ValueError("Blank-frame missing-landmark smoke check failed")
        _model.reset()
        report = {
            "status": "ok",
            "host": platform.node(),
            "platform": platform.platform(),
            "python": sys.executable,
            "cpu_affinity": len(os.sched_getaffinity(0)),
            "pbs_job": os.environ.get("PBS_JOBID"),
            "opencv_threads": cv2.getNumThreads(),
            "model_initialization_and_inference": "passed",
            "provenance": config,
        }
        if args.report:
            atomic_json(args.report, report)
        print(json.dumps(report, indent=2))
    finally:
        _model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--report", type=Path)
    check.set_defaults(func=check_environment)
    inventory = commands.add_parser("manifest")
    inventory.add_argument("--input", required=True, type=Path)
    inventory.add_argument("--manifest", required=True, type=Path)
    inventory.add_argument("--metadata-csv", action="append", type=Path)
    inventory.add_argument("--video-column", default="Video file")
    inventory.set_defaults(func=build_manifest)
    extraction = commands.add_parser("run")
    extraction.add_argument("--manifest", required=True, type=Path)
    extraction.add_argument("--output", required=True, type=Path)
    extraction.add_argument("--workers", type=int, default=8)
    extraction.add_argument("--shards", type=int, default=1)
    extraction.add_argument("--shard", type=int, default=0)
    extraction.add_argument("--limit", type=int, default=0)
    extraction.add_argument("--allow-login", action="store_true")
    extraction.set_defaults(func=run)
    verify = commands.add_parser("validate")
    verify.add_argument("npz", type=Path)
    verify.set_defaults(func=lambda a: print(json.dumps(validate_npz(a.npz), indent=2)))
    args = parser.parse_args()
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())

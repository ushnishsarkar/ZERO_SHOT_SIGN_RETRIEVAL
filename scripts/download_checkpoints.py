"""Download trained checkpoints from the repository's GitHub release and verify them.

    python scripts/download_checkpoints.py --runs S-G_u0_s0 H-G_u0_Linfonce_X_s0     # named runs
    python scripts/download_checkpoints.py --match "^S-G_u0_s"                        # runs matching a regex
    python scripts/download_checkpoints.py --all                                      # every run (about 24 GB)

Each checkpoint is written to runs/<run>/best.pt, where evaluate.py looks for it; the SignCLIP checkpoints go to
runs/SignCLIP_noface_s<seed>/checkpoint_best.pt (reassembled from their parts). Every file is checked against the
SHA-256 in data/checkpoints.csv; existing files that match are skipped. Checkpoints kept inside a .tar of the release
are read from it with an HTTP range request (column offset of data/release_assets.csv). The release is tag checkpoints-v1 of the
GitHub repository given by --repo (default: the `origin` remote of this clone).
"""
import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = "checkpoints-v1"


def origin():
    try:
        url = subprocess.run(["git", "remote", "get-url", "origin"], cwd=REPO_DIR, capture_output=True,
                             text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(\.git)?$", url)
    return m.group(1) if m else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dst, offset=None, size=None, tries=4):
    """Download url, or only the bytes [offset, offset + size) of it."""
    tmp = dst + ".download"
    for k in range(tries):
        try:
            head = {} if offset is None else {"Range": f"bytes={offset}-{offset + size - 1}"}
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=60) as r, open(tmp, "wb") as f:
                skip = offset if offset and r.status != 206 else 0  # server without range support: read past the start
                while skip:
                    n = len(r.read(min(skip, 1 << 20)))
                    if not n:
                        raise OSError("file ended early")
                    skip -= n
                left = size if offset is not None else None
                while left is None or left:
                    b = r.read(1 << 20 if left is None else min(left, 1 << 20))
                    if not b:
                        break
                    f.write(b)
                    left = None if left is None else left - len(b)
            os.replace(tmp, dst)
            return
        except OSError as e:
            if k == tries - 1:
                raise SystemExit(f"download failed: {url}: {e}")
            time.sleep(5 * (k + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--runs", nargs="+")
    g.add_argument("--match")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--repo", default=None, help="owner/repository on GitHub (default: the origin remote)")
    ap.add_argument("--base-url", default=None, help="download from this URL instead of the GitHub release")
    a = ap.parse_args()
    expected = {r["run"]: r["checkpoint_sha256"] for r in csv.DictReader(open(os.path.join(REPO_DIR, "data", "checkpoints.csv")))}
    assets = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(REPO_DIR, "data", "release_assets.csv"))):
        assets[r["run"]].append(r)
    runs = sorted(expected) if a.all else [r for r in sorted(expected) if re.search(a.match, r)] if a.match else a.runs
    unknown = [r for r in runs if r not in expected]
    if unknown or not runs:
        raise SystemExit(f"unknown runs: {unknown[:5]} (see data/checkpoints.csv)" if unknown else "no run selected")
    base = a.base_url
    if base is None:
        repo = a.repo or origin()
        if not repo:
            raise SystemExit("give --repo owner/repository (no GitHub origin remote found)")
        base = f"https://github.com/{repo}/releases/download/{TAG}"
    for i, run in enumerate(runs, 1):
        name = "checkpoint_best.pt" if run.startswith("SignCLIP_") else "best.pt"
        dst = os.path.join(REPO_DIR, "runs", run, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and sha256(dst) == expected[run]:
            print(f"[{i}/{len(runs)}] {run}: present", flush=True)
            continue
        parts = sorted(assets[run], key=lambda r: int(r["part"]))
        tmp = dst + ".parts"
        with open(tmp, "wb") as out:
            for p in parts:
                piece = dst + f".part{p['part']}"
                fetch(f"{base.rstrip('/')}/{p['asset']}", piece,
                      int(p["offset"]) if p["offset"] else None, int(p["bytes"]))
                if sha256(piece) != p["sha256"]:
                    raise SystemExit(f"{p['asset']}: checksum mismatch")
                with open(piece, "rb") as f:
                    for b in iter(lambda: f.read(1 << 24), b""):
                        out.write(b)
                os.remove(piece)
        if sha256(tmp) != expected[run]:
            os.remove(tmp)
            raise SystemExit(f"{run}: checksum mismatch after download")
        os.replace(tmp, dst)
        print(f"[{i}/{len(runs)}] {run}: ok", flush=True)


if __name__ == "__main__":
    sys.exit(main())

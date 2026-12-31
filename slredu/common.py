"""Shared definitions for the SL-ReDu (Greek Sign Language) evaluation: official folds, the corrupt clip, the three models."""
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
DATA = os.path.join(REPO, "data", "slredu")                    # ignored by git
RUNS = {"H-G": "H-G_u0_Linfonce_X", "LF4": "H-G_u0_Linfonce_X_LF4", "Joint-H": "H-G_u0_Linfonce"}
# this member of the official archive fails its checksum and cannot be decoded; it is left out of every gallery and is never a query
CORRUPT = {"signer14/s14_g275_r2_rgb"}
NAME = re.compile(r"signer(\d\d)/s\d\d_g(\d{3})_r\d_rgb")
DRAWS, DRAW_SEED = 100, 20261230


def signer(video):
    return int(NAME.fullmatch(video).group(1))


def sign(video):
    return int(NAME.fullmatch(video).group(2))


def folds(data):
    """Official signer-independent lists: {fold: (training clips = gallery source, test clips = queries)}."""
    z = zipfile.ZipFile(os.path.join(data, "splits.zip"))
    out = {f: tuple(z.read(f"splits/SI/fold{f}_{p}_set.csv").decode().split() for p in ("train", "test")) for f in range(1, 8)}
    for tr, te in out.values():
        assert len({signer(v) for v in tr}) == 18 and len({signer(v) for v in te}) == 3
        assert not {signer(v) for v in tr} & {signer(v) for v in te} and not CORRUPT & set(te)
    assert len({v for _, te in out.values() for v in te}) == 7549
    return out

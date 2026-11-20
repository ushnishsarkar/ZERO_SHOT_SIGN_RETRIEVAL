"""Arrange CISLR videos for eval_dictionary.py (gallery = prototypes, queries = test set).

    python prep_cislr.py --root <CISLR download dir> --out <dir>

<root> holds dataset.csv, prototype.csv, test.csv and the unzipped videos
(<uid>.mp4, anywhere below <root>). Writes symlinks
    <out>/gallery/<gloss>/<uid>.mp4   (prototype.csv)
    <out>/queries/<gloss>/<uid>.mp4   (test.csv)
so that the folder name is the word, as eval_dictionary.py expects. Checks that
no video is in both lists, that every test gloss has a prototype, and that every
listed video exists; writes <out>/prep_report.json.
"""
import argparse
import csv
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

videos = {os.path.splitext(os.path.basename(p))[0]: os.path.abspath(p)
          for p in glob.glob(os.path.join(a.root, "**", "*.mp4"), recursive=True)}


def rows(name):
    with open(os.path.join(a.root, name), newline="") as f:
        return [(r["uid"], r["gloss"].strip().lower()) for r in csv.DictReader(f)]


proto, test = rows("prototype.csv"), rows("test.csv")
overlap = {u for u, _ in proto} & {u for u, _ in test}
assert not overlap, f"{len(overlap)} videos are both prototype and test"
pg = {g for _, g in proto}
no_proto = sorted({g for _, g in test} - pg)
missing = [u for u, _ in proto + test if u not in videos]
# a gloss name with '/' would break the folder layout
assert not any("/" in g for _, g in proto + test), "gloss with '/'"

for part, lst in (("gallery", proto), ("queries", test)):
    for u, g in lst:
        if u not in videos:
            continue
        d = os.path.join(a.out, part, g)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, u + ".mp4")
        if not os.path.lexists(dst):
            os.symlink(videos[u], dst)

rep = {"n_videos_found": len(videos), "n_prototype": len(proto), "n_test": len(test),
       "n_prototype_glosses": len(pg), "test_glosses_without_prototype": no_proto,
       "listed_but_missing": missing}
json.dump(rep, open(os.path.join(a.out, "prep_report.json"), "w"), indent=1)
print({k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()})

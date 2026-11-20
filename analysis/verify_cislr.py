"""Independent re-computation of the CISLR dictionary-search results (audit).

    python analysis/verify_cislr.py      # writes analysis/verify_cislr.json

Labels come from CISLR's prototype.csv / test.csv (uid -> gloss), not from the
folder names eval_dictionary.py uses. Embeddings are computed with
eval_dictionary.read_dir / embed (their equality with the training-time cache
was checked by the LSA64 self-test); similarity is verify_independent.sim in
float64 and the rank of the true word is counted directly (1 + number of
dictionary entries scored strictly higher; one entry per word). Compared with
analysis/dictionary_eval_cislr.json. Also reports Hit@1 when the 422 videos taken
by the header-tolerant extractor are left out (queries that are such videos, or
whose dictionary entry is).
"""
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import verify_independent as V  # noqa: E402
from eval_dictionary import embed, read_dir  # noqa: E402
from occlusion import load_model  # noqa: E402

C = os.environ.get("HYPRET_CISLR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cislr"))  # as paths.CISLR
TOL = "9c938ab6"  # code_sha256 prefix of historical_extractor_hdrtol.py


def table(name):
    with open(os.path.join(C, name), newline="") as f:
        return {r["uid"]: r["gloss"].strip().lower() for r in csv.DictReader(f)}


def tolerant(npz_dir):
    out = set()
    import glob
    for f in glob.glob(os.path.join(npz_dir, "**", "*.npz"), recursive=True):
        m = json.loads(str(np.load(f)["metadata_json"]))
        if m["identity"]["extractor"]["code_sha256"].startswith(TOL):
            out.add(m["identity"]["video"]["video_id"])
    return out


proto, test = table("prototype.csv"), table("test.csv")
G = read_dir(os.path.join(C, "eval", "gallery_npz"))
Q = read_dir(os.path.join(C, "eval", "queries_npz"))
vid = lambda c: os.path.splitext(os.path.basename(c[3]))[0]  # noqa: E731
assert sorted(vid(c) for c in G) == sorted(proto) and sorted(vid(c) for c in Q) == sorted(test)
words = sorted(set(proto.values()))
assert len(words) == len(proto), "more than one prototype per word"
code = {w: i for i, w in enumerate(words)}
g_lab = torch.tensor([code[proto[vid(c)]] for c in G])
q_lab = torch.tensor([code[test[vid(c)]] for c in Q])
tol = tolerant(os.path.join(C, "eval", "gallery_npz")) | tolerant(os.path.join(C, "eval", "queries_npz"))
tol_g_words = {proto[v] for v in tol if v in proto}
clean = torch.tensor([vid(c) not in tol and test[vid(c)] not in tol_g_words for c in Q])
rep = json.load(open(os.path.join(HERE, "dictionary_eval_cislr.json")))["per_run"]

out, bad = {"n_tolerant_videos": len(tol), "n_clean_queries": int(clean.sum())}, []
for name in rep:
    if name.startswith("raw-"):
        continue  # learning-free references: rank computation is the same; checked via the trained runs
    run = os.path.join(ROOT, "runs", name)
    geo, c = V.geometry_of(run) if os.path.exists(os.path.join(run, "config.json")) else ("sphere", None)
    model = load_model(run)
    Eg, Eq = embed(model, G).double(), embed(model, Q).double()
    Eg, Eq = (Eg[:, None] if Eg.dim() == 2 else Eg), (Eq[:, None] if Eq.dim() == 2 else Eq)
    S = torch.cat([V.sim(Eq[i:i + 512], Eg, geo, c) for i in range(0, len(Q), 512)]).cpu()
    pos = g_lab[None, :] == q_lab[:, None]
    assert (pos.sum(1) == 1).all()
    s_true = S[pos]
    rank = 1 + (S > s_true[:, None]).sum(1)
    ties = int(((S == s_true[:, None]) & ~pos).any(1).sum())
    got = {"hit@1": (rank <= 1).double().mean().item() * 100, "hit@5": (rank <= 5).double().mean().item() * 100,
           "hit@10": (rank <= 10).double().mean().item() * 100, "mrr": (1 / rank.double()).mean().item(),
           "hit@1_clean": (rank[clean] <= 1).double().mean().item() * 100}
    r = rep[name]
    ok = all(abs(r[k] - got[k]) < 0.05 for k in ("hit@1", "hit@5", "hit@10")) and abs(r["mrr"] - got["mrr"]) < 5e-4
    out[name] = {"reported": {k: r[k] for k in ("hit@1", "hit@5", "hit@10", "mrr")}, "recomputed": got,
                 "ties_with_true": ties, "ok": bool(ok)}
    print(name, "ok" if ok else "MISMATCH", {k: round(v, 3) for k, v in got.items()}, "ties", ties, flush=True)
    if not ok:
        bad.append(name)
json.dump(out, open(os.path.join(HERE, "verify_cislr.json"), "w"), indent=1)
print(f"\n{len(out) - 2} runs checked, {len(bad)} problems {bad}")

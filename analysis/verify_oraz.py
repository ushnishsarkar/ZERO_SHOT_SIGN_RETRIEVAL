"""Independent re-computation of the AUTSL comparison protocol (Table 5; audit).

    python analysis/verify_oraz.py       # writes analysis/verify_oraz.json

Re-implements, without eval_autsl_oraz.py / metrics.py: for each of 100 draws
(numpy default_rng(1000 + draw)), every AUTSL sign present in both the train
and test split gets four random train clips in the gallery and one random test
clip as query (same draw procedure as stated in the paper). Similarity is
verify_independent.sim (float64; geometry and curvature from the checkpoint,
cosine for OpenHands). Hit@1 / Hit@10 and AP (mean precision at the ranks of
the four relevant clips) are recomputed and compared with <run>/autsl_oraz.json.
Also checks that no query shares a signer with its gallery clips.
"""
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
from data import Bank  # noqa: E402
from evaluate import POPULATIONS  # noqa: E402

RUNS = os.path.join(ROOT, "runs")
dev = "cuda" if torch.cuda.is_available() else "cpu"
bname, keep = POPULATIONS["autsl"]
b = Bank(bname)
meta = [m for m in b.meta if keep(m)]
split = np.array([m["split"] for m in meta])
ix = json.load(open(os.path.join(RUNS, "S-G_u0_s0", "eval_v2", "autsl_index.json")))
assert ix["uids"] == [m["uid"] for m in meta]
lab, sig = np.array(ix["labels"]), np.array(ix["signers"])

tr, te = {}, {}
for k in np.flatnonzero(split == "train"):
    tr.setdefault(lab[k], []).append(k)
for k in np.flatnonzero(split == "test"):
    te.setdefault(lab[k], []).append(k)
signs = sorted(set(tr) & set(te))
draws = []
for s in range(100):
    rng = np.random.default_rng(1000 + s)
    g = np.concatenate([rng.choice(tr[c], 4, replace=False) for c in signs])
    q = np.array([rng.choice(te[c]) for c in signs])
    assert not np.isin(sig[q], sig[g]).any(), "a query signer appears in the gallery"
    draws.append((q, g))

RUN_LIST = (["baseline_openhands-slgcn", "baseline_openhands-stgcn", "untrained_S-G_s0"] +
            [f"{a}_s{s}" for a in ("S-G_u0", "S-G_u0_Linfonce", "S-G_u0_X", "H-G_u0_Linfonce_X") for s in range(3)])
report, bad = {"n_signs": len(signs)}, []
for name in RUN_LIST:
    run = os.path.join(RUNS, name)
    if name.startswith("baseline_openhands"):
        geo, c = "sphere", None
    elif os.path.exists(os.path.join(run, "config.json")):
        geo, c = V.geometry_of(run)
    else:  # untrained reference: spherical global head
        geo, c = "sphere", None
    d = next(os.path.join(run, e) for e in ("eval_v2", "eval") if os.path.exists(os.path.join(run, e, "autsl_emb.npy")))
    assert json.load(open(os.path.join(d, "autsl_index.json")))["uids"] == ix["uids"]
    E = torch.as_tensor(np.load(os.path.join(d, "autsl_emb.npy")), dtype=torch.float64, device=dev)
    E = E[:, None] if E.dim() == 2 else E
    h1, h10, ap, ties = [], [], [], 0
    for q, g in draws:
        S = V.sim(E[q], E[g], geo, c)
        rel = torch.as_tensor(lab[g][None] == lab[q][:, None], device=dev)
        order = S.argsort(1, descending=True)
        r = torch.gather(rel, 1, order)
        srt = torch.gather(S, 1, order)
        ties += int((srt[:, 0] == srt[:, 1]).sum())
        h1.append(r[:, 0].double().mean().item() * 100)
        h10.append(r[:, :10].any(1).double().mean().item() * 100)
        ranks = torch.arange(1, r.shape[1] + 1, device=dev, dtype=torch.float64)
        prec = r.double().cumsum(1) / ranks
        ap.append(((prec * r).sum(1) / r.sum(1)).mean().item())
    got = {"hit@1": np.mean(h1), "hit@10": np.mean(h10), "ap": np.mean(ap)}
    rep = json.load(open(os.path.join(run, "autsl_oraz.json")))
    cell = {k: {"reported": rep[k], "recomputed": float(v)} for k, v in got.items()}
    cell["top_ties"] = ties
    ok = abs(rep["hit@1"] - got["hit@1"]) < 0.01 and abs(rep["hit@10"] - got["hit@10"]) < 0.01 and \
        abs(rep["ap"] - got["ap"]) < 1e-4 and rep["n_queries"] == len(signs)
    cell["ok"] = bool(ok)
    report[name] = cell
    if not ok:
        bad.append((name, cell))
    print(name, "ok" if ok else "MISMATCH", {k: round(v, 4) for k, v in got.items()}, flush=True)
json.dump(report, open(os.path.join(HERE, "verify_oraz.json"), "w"), indent=1)
print(f"\n{len(RUN_LIST)} runs, {len(signs)} signs, {len(bad)} problems")
for x in bad:
    print("  ", x)

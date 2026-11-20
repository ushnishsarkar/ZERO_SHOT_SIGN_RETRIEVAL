"""Independent re-computation of the reference-method results (audit).

    python analysis/verify_baselines.py      # writes analysis/verify_baselines.json

Companion of verify_independent.py for the runs that have no checkpoint:
  * OpenHands SL-GCN / ST-GCN and the untrained S-G reference: cosine similarity on the saved embeddings
    (eval/<pop>_emb.npy), whole-xs, 1+1-xs and 4+1-xs;
  * raw keypoints (all / hands): the flattened, L2-normalised [64 x landmarks
    x 2] vector rebuilt from the shared preprocessing (data.features on the
    evaluation resampling) and compared by cosine; the feature slices are
    re-stated here, not imported from baseline_raw.py;
  * DTW (angle DTW, nDTWpp): the saved pair distances (dist/<pop>.npz) scored
    on the saved trial files, nearest gallery clip by distance.
Protocols, ties and Hit@1 use verify_independent's own functions (float64); cosine
is restated here so that all-zero raw vectors score 0 instead of NaN. Each cell is compared with the run's results.json; a cell passes if
the reported value lies within the pessimistic-optimistic tie range +- 0.01.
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

RUNS = os.path.join(ROOT, "runs")
dev = "cuda" if torch.cuda.is_available() else "cpu"
# channels of data.features: 0-1 normalised x, y; 2-3 part-relative x, y; landmarks 0-41 hands, 42-54 body
RAW = {"all": (slice(0, 55), slice(0, 2)), "hands": (slice(0, 42), slice(2, 4))}


def cos(q, g):
    """cosine for [n, 1, D] x [m, 1, D]; an all-zero vector (no landmarks of the part in the clip) has
    similarity 0 to everything, as in the evaluated baselines (V.sim would divide 0 by 0)."""
    qn = q[:, 0] / q[:, 0].norm(dim=-1, keepdim=True).clamp_min(1e-12)
    gn = g[:, 0] / g[:, 0].norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return qn @ gn.T


def score(E, lab, sig, proto):
    """E [n, 1, D] float64 on dev -> (pess, opt) Hit@1 in %."""
    if proto == "whole-xs":
        n, P, O, nv = len(lab), 0.0, 0.0, 0
        for s in range(0, n, 2048):
            qi = torch.arange(s, min(s + 2048, n), device=dev)
            S = cos(E[qi], E)
            drop = (qi[:, None] == torch.arange(n, device=dev)[None]) | (sig[qi][:, None] == sig[None])
            p, o, v, _ = V.hit1(S, lab[qi], lab, drop)
            P, O, nv = P + p * v, O + o * v, nv + v
        return P / nv, O / nv
    return trials(lambda q, g: cos(E[q], E[g]), lab, sig, proto)


def trials(simfn, lab, sig, proto, pop=None):
    z = np.load(os.path.join(V.CACHE, f"{pop or score.pop}_{proto}_n100_seed0.npz"))
    ps, os_ = [], []
    for t in range(100):
        q = torch.as_tensor(z[f"q{t}"], device=dev)
        g = torch.as_tensor(z[f"g{t}"], device=dev)
        drop = (q[:, None] == g[None]) | (sig[q][:, None] == sig[g][None])
        p, o, _, _ = V.hit1(simfn(q, g), lab[q], lab[g], drop)
        ps.append(p), os_.append(o)
    return float(np.mean(ps)), float(np.mean(os_))


def index_of(pop):
    from data import Bank
    from evaluate import POPULATIONS
    bname, keep = POPULATIONS[pop]
    b = Bank(bname)
    ids = [i for i, m in enumerate(b.meta) if keep(m)]
    return b, ids


def raw_embeddings(pop, kind):
    from data import features, resample_indices
    b, ids = index_of(pop)
    j, c = RAW[kind]
    out = []
    for i in ids:
        xy, valid = b.clip(i)
        t = resample_indices(len(xy), False, None)
        f, _ = features(xy[t], valid[t])
        v = torch.as_tensor(f[:, j, c], dtype=torch.float64).flatten()
        out.append(v / v.norm().clamp_min(1e-12))
    return torch.stack(out)[:, None].to(dev)


report, bad = {}, []
labels = {}
for pop in V.POPS:
    ix = json.load(open(os.path.join(RUNS, "S-G_u0_s0", "eval_v2", f"{pop}_index.json")))
    labels[pop] = (torch.as_tensor(ix["labels"], device=dev), torch.as_tensor(ix["signers"], device=dev), ix["uids"])

for name in ["baseline_openhands-slgcn", "baseline_openhands-stgcn", "baseline_raw-all", "baseline_raw-hands",
             "baseline_dtw-isa", "baseline_dtw-ndtw", "untrained_S-G_s0"]:
    # the untrained reference (spherical global head, no config.json) was scored with eval_v2 / results_v2.json
    edir, rfile = ("eval_v2", "results_v2.json") if name.startswith("untrained") else ("eval", "results.json")
    res = json.load(open(os.path.join(RUNS, name, rfile)))
    report[name] = {}
    for pop in V.POPS:
        lab, sig, uids = labels[pop]
        score.pop = pop
        if "openhands" in name or name.startswith("untrained"):
            ix = json.load(open(os.path.join(RUNS, name, edir, f"{pop}_index.json")))
            assert ix["uids"] == uids, f"{name} {pop}: order differs"
            E = torch.as_tensor(np.load(os.path.join(RUNS, name, edir, f"{pop}_emb.npy")), dtype=torch.float64, device=dev)
            E = E[:, None] if E.dim() == 2 else E
            cells = {p: score(E, lab, sig, p) for p in ("whole-xs", "1+1-xs", "4+1-xs")}
        elif "raw" in name:
            E = raw_embeddings(pop, name.split("-", 1)[1])
            cells = {p: score(E, lab, sig, p) for p in ("whole-xs", "1+1-xs", "4+1-xs")}
        else:
            z = np.load(os.path.join(RUNS, name, "dist", f"{pop}.npz"))
            n = len(uids)
            key = np.concatenate([z["pairs"][:, 0] * n + z["pairs"][:, 1], z["pairs"][:, 1] * n + z["pairs"][:, 0]])
            dd = np.concatenate([z["d"], z["d"]])
            o = np.argsort(key)
            key, dd = key[o], dd[o]

            def dsim(q, g):
                k = (q[:, None] * n + g[None]).cpu().numpy().ravel()
                pos = np.searchsorted(key, k)
                pos = np.minimum(pos, len(key) - 1)
                found = key[pos] == k
                same = (q[:, None] == g[None]).cpu().numpy().ravel()
                assert (found | same).all(), "a needed DTW pair is missing"
                v = np.where(found, dd[pos], np.inf)
                return -torch.as_tensor(v.reshape(len(q), len(g)), dtype=torch.float64, device=dev)
            cells = {p: trials(dsim, lab, sig, p, pop) for p in ("1+1-xs", "4+1-xs")}
        for p, (pe, op) in cells.items():
            rep = res[pop][p]["hit@1"]
            ok = pe - 0.01 <= rep <= op + 0.01
            report[name][f"{pop}/{p}"] = {"reported": rep, "recomputed_pess": pe, "recomputed_opt": op, "ok": bool(ok)}
            if not ok:
                bad.append((name, pop, p, rep, pe, op))
    print(name, "ok" if all(v["ok"] for v in report[name].values()) else "MISMATCH", len(report[name]), flush=True)

json.dump(report, open(os.path.join(HERE, "verify_baselines.json"), "w"), indent=1)
cells = [v for r in report.values() for v in r.values()]
diff = [abs(v["reported"] - min(max(v["reported"], v["recomputed_pess"]), v["recomputed_opt"])) for v in cells]
print(f"\n{len(report)} reference runs, {len(cells)} cells, {len(bad)} problems, max |reported - recomputed| "
      f"{max(diff):.4f} points")
for b in bad:
    print("  ", b)

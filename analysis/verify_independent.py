"""Independent re-computation of reported retrieval metrics (audit).

    python analysis/verify_independent.py [--runs runs/X ...] [--device cuda]

For every trained run with saved embeddings (eval_v2/<pop>_emb.npy and
<pop>_index.json), Hit@1 is recomputed WITHOUT the project's metric or
similarity code:
  * similarity re-implemented here in float64: sphere = mean cosine over part
    slots; Euclidean = -sqrt(sum_p ||x_p - y_p||^2); hyperbolic = -sqrt(sum_p
    d_c(x_p, y_p)^2) with the Poincare distance in arccosh form
    d_c = arccosh(1 + 2c||x-y||^2 / ((1-c||x||^2)(1-c||y||^2))) / sqrt(c),
    c read from the checkpoint (softplus(c_raw) clamped to [1e-3, 10]);
  * protocols re-implemented: whole-xs (all clips query all others; same
    clip and same-signer clips removed), 1+1-xs and 4+1-xs (the saved trial
    files; same-signer gallery clips removed per query);
  * Hit@1 = top-ranked remaining gallery clip has the query's label; ties at
    the top are counted and scored pessimistically and optimistically.
Compared with results_v2.json; any |difference| > 0.01 points is reported.
Data check: exact duplicate recordings (identical cached landmarks) are found
per population; for every cell, Hit@1 is also recomputed with a query's
duplicates removed from the gallery ("dedup"), to bound their effect.
Writes analysis/verify_independent.json.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache", "trials")
POPS = ["autsl", "slovo", "include", "lsa64", "wlpsl", "ssl"]
PROTOS = {"whole-xs": None, "1+1-xs": "1+1-xs", "4+1-xs": "4+1-xs"}


_DUP = {}


def dup_codes(pop):
    """population position -> position of its first identical recording (itself if unique)."""
    if pop not in _DUP:
        import hashlib
        import sys
        sys.path.insert(0, ROOT)
        from data import Bank
        from evaluate import POPULATIONS
        bname, keep = POPULATIONS[pop]
        b = Bank(bname)
        ids = [i for i, m in enumerate(b.meta) if keep(m)]
        first, code = {}, np.arange(len(ids))
        for k, i in enumerate(ids):
            xy, v = b.clip(i)
            code[k] = first.setdefault(hashlib.md5(xy.tobytes() + v.tobytes()).hexdigest(), k)
        _DUP[pop] = (code, [b.meta[i]["uid"] for i in ids])
    return _DUP[pop]


def geometry_of(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    arm = cfg["arm"]
    geo = {"S": "sphere", "E": "euclid", "H": "hyp"}[arm[0]]
    c = None
    if geo == "hyp":
        ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
        raw = ck["model"]["head.c_raw"].double()
        c = float(torch.nn.functional.softplus(raw).clamp(1e-3, 10.0))
    return geo, c


def sim(q, g, geo, c):
    """q [n, P, D], g [m, P, D] float64 -> [n, m], higher = closer."""
    if geo == "sphere":
        qn = q / q.norm(dim=-1, keepdim=True)
        gn = g / g.norm(dim=-1, keepdim=True)
        return torch.einsum("npd,mpd->nm", qn, gn) / q.shape[1]
    tot = torch.zeros(q.shape[0], g.shape[0], dtype=q.dtype, device=q.device)
    for p in range(q.shape[1]):
        d2 = torch.cdist(q[:, p], g[:, p]).pow(2)
        if geo == "hyp":
            nq = (1 - c * q[:, p].pow(2).sum(-1)).clamp_min(1e-15)
            ng = (1 - c * g[:, p].pow(2).sum(-1)).clamp_min(1e-15)
            arg = 1 + 2 * c * d2 / (nq[:, None] * ng[None, :])
            d2 = (torch.acosh(arg.clamp_min(1.0)) / np.sqrt(c)).pow(2)
        tot = tot + d2
    return -tot.sqrt()


def hit1(S, ql, gl, drop):
    """S [n, m]; drop [n, m] bool. Returns (pessimistic, optimistic, n_valid, n_ties)."""
    S = S.masked_fill(drop, float("-inf"))
    pos = (gl[None, :] == ql[:, None]) & ~drop
    valid = pos.any(1)
    top = S.max(1, keepdim=True).values
    at_top = (S == top) & ~drop
    top_pos = (at_top & pos).any(1)
    top_neg = (at_top & ~pos).any(1)
    ties = (at_top.sum(1) > 1)
    pess = (top_pos & ~top_neg)[valid].double().mean().item() * 100
    opt = top_pos[valid].double().mean().item() * 100
    return pess, opt, int(valid.sum()), int(ties[valid].sum())


def check_run(run, dev):
    # same precedence as analysis.py: results_v2.json (eval_v2/) if present, else results.json (eval/)
    v2 = False
    if os.path.exists(os.path.join(run, "results_v2.json")):
        v2 = "whole-xs" in json.load(open(os.path.join(run, "results_v2.json"))).get("asl_test", {})
    res = json.load(open(os.path.join(run, "results_v2.json" if v2 else "results.json")))
    if not v2 and "whole-xs" not in res.get("asl_test", {}):
        raise ValueError("no result file that analysis.py would use")
    edir = os.path.join(run, "eval_v2" if v2 else "eval")
    geo, c = geometry_of(run)
    out = {}
    for pop in POPS:
        e_path = os.path.join(edir, f"{pop}_emb.npy")
        if not os.path.exists(e_path) or pop not in res:
            continue
        E = torch.as_tensor(np.load(e_path), dtype=torch.float64, device=dev)
        if E.dim() == 2:
            E = E[:, None]
        ix = json.load(open(os.path.join(edir, f"{pop}_index.json")))
        lab = torch.as_tensor(ix["labels"], device=dev)
        sig = torch.as_tensor(ix["signers"], device=dev)
        code, uids = dup_codes(pop)
        assert uids == ix["uids"], f"{pop}: saved embedding order differs from the cache"
        dc = torch.as_tensor(code, device=dev)
        for proto, trial in PROTOS.items():
            if proto not in res[pop]:
                continue
            rep = res[pop][proto]["hit@1"]
            if trial is None:
                n = len(lab)
                vals, dedup = [], []
                for s in range(0, n, 2048):
                    qi = torch.arange(s, min(s + 2048, n), device=dev)
                    S = sim(E[qi], E, geo, c)
                    drop = (qi[:, None] == torch.arange(n, device=dev)[None]) | (sig[qi][:, None] == sig[None])
                    h_, _, n_, _ = hit1(S, lab[qi], lab, drop | (dc[qi][:, None] == dc[None]))
                    dedup.append((h_ * n_, n_))
                    S2 = S.masked_fill(drop, float("-inf"))
                    pos = (lab[None] == lab[qi][:, None]) & ~drop
                    valid = pos.any(1)
                    top = S2.max(1, keepdim=True).values
                    at_top = (S2 == top) & ~drop
                    vals.append(torch.stack([(at_top & pos).any(1) & ~(at_top & ~pos).any(1),
                                             (at_top & pos).any(1), valid, at_top.sum(1) > 1], 1))
                V = torch.cat(vals)
                v = V[:, 2]
                pess, opt = V[v, 0].double().mean().item() * 100, V[v, 1].double().mean().item() * 100
                nv, nt = int(v.sum()), int(V[v, 3].sum())
                dd = sum(a for a, _ in dedup) / max(1, sum(b for _, b in dedup))
            else:
                z = np.load(os.path.join(CACHE, f"{pop}_{trial}_n100_seed0.npz"))
                ps, os_, ds, ties, nv = [], [], [], 0, 0
                for t in range(100):
                    q = torch.as_tensor(z[f"q{t}"], device=dev)
                    g = torch.as_tensor(z[f"g{t}"], device=dev)
                    S = sim(E[q], E[g], geo, c)
                    drop = (q[:, None] == g[None]) | (sig[q][:, None] == sig[g][None])
                    p_, o_, n_, t_ = hit1(S, lab[q], lab[g], drop)
                    ds.append(hit1(S, lab[q], lab[g], drop | (dc[q][:, None] == dc[g][None]))[0])
                    ps.append(p_), os_.append(o_)
                    ties += t_
                    nv += n_
                pess, opt, nt, dd = float(np.mean(ps)), float(np.mean(os_)), ties, float(np.mean(ds))
            ok = pess - 0.01 <= rep <= opt + 0.01
            out[f"{pop}/{proto}"] = {"reported": rep, "recomputed_pess": pess, "recomputed_opt": opt,
                                     "n_valid": nv, "top_ties": nt, "ok": bool(ok), "dedup_pess": dd}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(ROOT, "paper", "verify_independent.json"))
    a = ap.parse_args()
    runs = a.runs or sorted(d for d in glob.glob(os.path.join(ROOT, "runs", "*_s[0-9]"))
                            if os.path.exists(os.path.join(d, "results_v2.json"))
                            or os.path.exists(os.path.join(d, "results.json")))
    report, bad, ties = {}, [], 0
    for r in runs:
        name = os.path.basename(r.rstrip("/"))
        try:
            report[name] = check_run(r, a.device)
        except Exception as e:  # reported, not hidden
            report[name] = {"error": repr(e)[:300]}
            bad.append((name, "error", repr(e)[:120]))
            continue
        for k, v in report[name].items():
            ties += v["top_ties"]
            if not v["ok"]:
                bad.append((name, k, v))
        print(name, "ok" if all(v["ok"] for v in report[name].values()) else "MISMATCH", len(report[name]), flush=True)
    json.dump(report, open(a.out, "w"), indent=1)
    cells = [v for r in report.values() for v in r.values() if isinstance(v, dict)]
    diff = [abs(v["reported"] - min(max(v["reported"], v["recomputed_pess"]), v["recomputed_opt"])) for v in cells]
    dd = {}
    for r in report.values():
        for k, v in r.items():
            if isinstance(v, dict):
                dd.setdefault(k, []).append(v["dedup_pess"] - v["recomputed_pess"])
    print(f"\n{len(runs)} runs, {len(cells)} cells, {len(bad)} problems, {ties} top-1 ties, "
          f"max |reported - recomputed| {max(diff):.4f} points")
    for k in sorted(dd):
        if max(abs(x) for x in dd[k]) > 0.005:
            print(f"  duplicates removed, {k}: change {min(dd[k]):+.2f} to {max(dd[k]):+.2f} points")
    for b in bad[:50]:
        print("  ", b)

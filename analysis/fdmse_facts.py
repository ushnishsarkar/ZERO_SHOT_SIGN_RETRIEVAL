"""FDMSE-ISL300 (seventh target, reported separately) -> analysis/fdmse_facts.json (read by all three manuscript builders).

    python analysis/fdmse_facts.py

Reads runs/*/results_fdmse.json (eval_fdmse.py) and the DTW results (dtw_baseline.py --populations fdmse),
the cache metadata and the dataset's own metadata. Every Hit@1 of the spherical runs is recomputed
independently from the saved embeddings and the saved trials (verify block); the builders refuse to run
unless all of them match.
"""
import csv
import json
import os
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(ROOT, "cache")
METADATA = os.environ.get("FDMSE_METADATA", "FDMSE-ISL300/metadata_300.csv")
PROTOS = ("1+1-xs", "4+1-xs", "whole-xs", "1+1")  # 1+1: same-signer gallery clips allowed
GEOS, AGGS = "SEH", "GPFT"


def res(run):
    if run.startswith("baseline_dtw"):
        return json.load(open(os.path.join(RUNS, run, "results.json"))).get("fdmse")
    f = os.path.join(RUNS, run, "results_fdmse.json")
    return json.load(open(f))["fdmse"] if os.path.exists(f) else None


def hit(run, proto):
    r = res(run)
    return None if r is None or proto not in r else r[proto]["hit@1"]


def seeds(base, n=3):
    return [f"{base}_s{s}" for s in range(n)]


def stat(runs, proto):
    v = [hit(r, proto) for r in runs]
    if any(x is None for x in v):
        return None
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "n_seeds": len(v)}


def arm(g, a, loss="supcon", sep=False):
    return f"{g}-{a}_u0" + ("_Linfonce" if loss == "infonce" else "_Lproxynca" if loss == "proxynca"
                            else "_Lce" if loss == "ce" else "") + ("_X" if sep else "")


out = {}
# ---- dataset
meta = json.load(open(os.path.join(CACHE, "fdmse_meta.json")))
rows = [r for r in csv.DictReader(open(METADATA)) if r["video_dir"].endswith("/front")]
per_word = Counter(r["word"] for r in rows)
out["dataset"] = {
    "n_clips": len(meta), "n_words": len({m["label"] for m in meta}), "n_signers": len({m["signer"] for m in meta}),
    "n_metadata_front": len(rows), "words_short": {w: n for w, n in per_word.items() if n < 20},
    "split_signers": {s: len({r["subject_id"] for r in rows if r["split"] == s}) for s in ("train", "val", "test")},
    "frames_median": float(np.median([m["length"] for m in meta])), "fallback": sum(m["fallback"] for m in meta),
}
# ---- reference and transfer rows (same rows as the transfer table)
TRANSFER = [("raw", ["baseline_raw-all"]), ("ndtw", ["baseline_dtw-ndtw"]), ("isa", ["baseline_dtw-isa"]),
            ("untrained", ["untrained_S-G_s0"]), ("oh-slgcn", ["baseline_openhands-slgcn"]),
            ("oh-stgcn", ["baseline_openhands-stgcn"]), ("S-G", seeds("S-G_u0")),
            ("S-G~infonce", seeds("S-G_u0_Linfonce")), ("H-G^X~infonce", seeds("H-G_u0_Linfonce_X"))]
out["transfer"] = {k: {p: stat(r, p) for p in PROTOS} for k, r in TRANSFER}
# ---- ablation on FDMSE alone (1+1-xs, seeds 0-2 unless stated)
P = "1+1-xs"
m3 = lambda base: stat(seeds(base), P)["mean"]
out["nce_minus_supcon_joint"] = {f"{g}-{a}": m3(arm(g, a, "infonce")) - m3(arm(g, a)) for g in GEOS for a in AGGS}
out["sep_gain"] = {f"{g}-{a}{'~infonce' if l == 'infonce' else ''}": m3(arm(g, a, l, True)) - m3(arm(g, a, l))
                   for l in ("supcon", "infonce") for g in GEOS for a in AGGS}
OBJ = ("S-G", "E-G", "H-G", "H-F")   # the four heads of the objective figure
# full grid: 12 heads x {SupCon, InfoNCE} x {joint, separated}, seeds 0-2, one-shot and whole population
out["grid"] = {f"{g}-{a}{'~infonce' if l == 'infonce' else ''}{'^X' if x else ''}":
               {p: stat(seeds(arm(g, a, l, x)), p) for p in ("1+1-xs", "whole-xs")}
               for g in GEOS for a in AGGS for l in ("supcon", "infonce") for x in (False, True)}
out["objective"] = {h: {l: (m3(arm(h[0], h[2], l)) if stat(seeds(arm(h[0], h[2], l)), P) else None)
                        for l in ("ce", "supcon", "infonce", "proxynca")} for h in OBJ}
geo8 = {}
for l in ("supcon", "infonce"):
    for a in AGGS:
        geo8[f"{a}{'~infonce' if l == 'infonce' else ''}"] = {g: stat(seeds(arm(g, a, l), 8), P)["mean"] for g in GEOS}
out["geometry8"] = geo8
spread = {k: max(v.values()) - min(v.values()) for k, v in geo8.items()}
out["geometry8_spread"] = spread
out["geometry8_spread_max_excl_HT_infonce"] = max(v for k, v in spread.items() if k != "T~infonce")
out["ht_infonce_gap"] = [geo8["T~infonce"][g] - geo8["T~infonce"]["H"] for g in "SE"]
# hyperbolic best of the three spaces for the product (P) and barycentre (F) heads under both objectives
out["hyperbolic_best_PF"] = all(max(geo8[k], key=geo8[k].get) == "H" for k in ("P", "F", "P~infonce", "F~infonce"))
# the same spread on each single target of the six-target study (results_v2.json, 8 seeds, joint), for comparison
SIX = ["autsl", "slovo", "include", "lsa64", "wlpsl", "ssl"]


def six(run):
    for f in ("results_v2.json", "results.json"):
        p = os.path.join(RUNS, run, f)
        if os.path.exists(p):
            d = json.load(open(p))
            if "whole-xs" in d.get("asl_test", {}):
                return d
    raise FileNotFoundError(run)


per_target = {t: 0.0 for t in SIX}
for key in geo8:
    if key == "T~infonce":
        continue
    a, l = key[0], ("infonce" if key.endswith("~infonce") else "supcon")
    m = {g: np.mean([[six(r)[t][P]["hit@1"] for t in SIX] for r in seeds(arm(g, a, l), 8)], 0) for g in GEOS}
    sp = np.ptp(np.stack([m[g] for g in GEOS]), 0)
    per_target = {t: max(per_target[t], float(x)) for t, x in zip(SIX, sp)}
out["six_target_single_spread_max"] = per_target


# ---- independent recomputation of Hit@1 for every spherical run (cosine on saved embeddings, saved trials).
# float64 here, float32 in evaluate.py: a near-tie can flip one query of one trial, i.e. 1/300 point; any larger
# difference fails; the differing cases are listed
def recompute(run, proto):
    d = os.path.join(RUNS, run, "eval_fdmse")
    emb = np.load(os.path.join(d, "fdmse_emb.npy")).astype(np.float64)
    idx = json.load(open(os.path.join(d, "fdmse_index.json")))
    lab, sig = np.array(idx["labels"]), np.array(idx["signers"])
    k = proto.split("+")[0]
    z = np.load(os.path.join(CACHE, "trials", f"fdmse_{k}+1-xs_n100_seed0.npz"))
    acc = []
    for t in range(100):
        q, g = z[f"q{t}"], z[f"g{t}"]
        s = np.einsum("npd,mpd->nm", emb[q], emb[g]) / emb.shape[1]
        s[(sig[q][:, None] == sig[g][None, :]) | (q[:, None] == g[None, :])] = -np.inf
        acc.append(100 * np.mean(lab[g][s.argmax(1)] == lab[q]))
    return float(np.mean(acc))


checked, worst, off = 0, 0.0, []
for d in sorted(os.listdir(RUNS)):
    if not d.startswith("S-") or res(d) is None:
        continue
    for proto in ("1+1-xs", "4+1-xs"):
        diff = abs(recompute(d, proto) - hit(d, proto))
        worst = max(worst, diff)
        if diff > 1e-6:
            off.append([d, proto, diff])
        checked += 1
n_results = sum(os.path.exists(os.path.join(RUNS, d, "results_fdmse.json")) for d in os.listdir(RUNS))
out["verify"] = {"checked": checked, "max_abs_diff": worst, "differing": off,
                 "all_ok": worst <= 1 / 300 + 1e-9 and checked > 0,
                 "n_result_files": n_results,
                 # the DTW methods are scored on the trial protocols only, as on the six targets
                 "all_present": all(v is not None for k, t in out["transfer"].items() for p, v in t.items()
                                    if not (p == "whole-xs" and k in ("ndtw", "isa")))}
json.dump(out, open(os.path.join(HERE, "fdmse_facts.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("dataset", "verify")}, indent=1))
print("1+1-xs:", {k: round(v["1+1-xs"]["mean"], 1) for k, v in out["transfer"].items()})
print("geometry spread max (excl. H-T InfoNCE): %.2f" % out["geometry8_spread_max_excl_HT_infonce"])

"""Tables for the compact (10-12 page) manuscript -> analysis/tables_compact.json.

All values are read from the runs through analysis.grid (seeds 0-2 unless
stated) or copied from tables.json / tables_d6d9.json; nothing is typed in.
Cells whose runs are missing are written as "pending".

    python analysis/build_compact.py
"""
import json
import re
import os

import numpy as np

import analysis as A
import analysis_d6d8  # noqa: F401  (^X run names, OpenHands references)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
T = json.load(open(os.path.join(HERE, "tables.json")))
TD = json.load(open(os.path.join(HERE, "tables_d6d9.json")))
GEOS = {"S": "Spherical", "E": "Euclidean", "H": "Hyperbolic"}
AGGS = {"G": "Global", "P": "Part, product", "F": "Part, barycentre", "T": "Part, token attn."}
PEND = "pending"


def grid(arm, proto, seeds=(0, 1, 2)):
    old = A.SEEDS
    A.SEEDS = tuple(seeds)
    try:
        return A.grid(arm, proto, "hit@1", 1.0)
    finally:
        A.SEEDS = old


def ms(arm, proto, seeds=(0, 1, 2), sd=True):
    """six-target mean, 'mean ± SD' over seeds (plain mean for deterministic references)"""
    g = grid(arm, proto, seeds)
    if g is None:
        return PEND
    m = g.mean(1)
    if not sd or np.ptp(m) == 0:
        return f"{m.mean():.1f}"
    return f"{m.mean():.1f} ± {m.std(ddof=1):.1f}"


C = {}
# Table 1: datasets (name, language, clips, signs, signers, role)
C["data"] = [[r[0], r[1], r[2], r[3], r[4], "source" if r[0] == "ASL-Citizen" else "target"] for r in T["datasets"]]
# Signers: distinct people. LSA64 subject 10 was recorded in two sessions and carries two identities in the cache
# ("lsa64:010:session1/2", disjoint signs); Table 1 counts the person once. Other datasets are unchanged.
_cache = os.path.join(os.path.dirname(HERE), "cache")
_key = {"ASL-Citizen": "asl", "AUTSL": "autsl", "Slovo": "slovo", "INCLUDE": "include", "LSA64": "lsa64"}
for _r in C["data"]:
    if _r[0] in _key and os.path.exists(os.path.join(_cache, f"{_key[_r[0]]}_meta.json")):
        _m = json.load(open(os.path.join(_cache, f"{_key[_r[0]]}_meta.json")))
        _sig = {re.sub(r":session\d+$", "", x["signer"]) for x in _m if x.get("signer") is not None}
        if _r[0] == "LSA64":
            assert len(_sig) == 10 and _r[4] == "11", (_r, len(_sig))
        elif str(len(_sig)) != _r[4]:
            raise SystemExit(f"signer count mismatch for {_r[0]}: cache {len(_sig)} vs tables.json {_r[4]}")
        _r[4] = str(len(_sig))

# Table 2: transfer, one-shot cross-signer Hit@1 per target, and six-target means of 1+1 and 4+1
TRANSFER = [("Raw keypoints, cosine", "raw-all"), ("nDTWpp (Jiang et al., 2025)", "dtw-ndtw"),
            ("Angle DTW (Dong, 2026)", "dtw-isa"), ("Untrained encoder", "untrained"),
            ("OpenHands SL-GCN, WLASL", "oh-slgcn"), ("OpenHands ST-GCN, WLASL", "oh-stgcn"),
            ("Ours: S-G, SupCon", "S-G"), ("Ours: S-G, InfoNCE", "S-G~infonce"),
            ("Ours: H-G separated, InfoNCE", "H-G^X~infonce")]
C["transfer"] = []
for lab, arm in TRANSFER:
    g = grid(arm, "1+1-xs")
    per = [PEND] * 6 if g is None else [f"{v:.1f}" for v in g.mean(0)]
    C["transfer"].append([lab, *per, ms(arm, "1+1-xs", sd=False), ms(arm, "4+1-xs", sd=False)])
# in-language reference: the ASL-Citizen test split (source language, unseen signers), same protocols and seeds;
# the DTW methods were scored on the six targets only (None -> "–")
def asl_test(arm, proto, seeds=(0, 1, 2)):
    old = A.TARGETS
    A.TARGETS = ["asl_test"]
    try:
        g = grid(arm, proto, seeds)
    finally:
        A.TARGETS = old
    return "–" if g is None else f"{g.mean():.1f}"


C["transfer_asl"] = {proto: {lab: asl_test(arm, proto) for lab, arm in TRANSFER} for proto in ("1+1-xs", "4+1-xs")}

# ASL-Citizen test, whole-population cross-signer: Hit@1/5/10 (%) and MRR, mean over seeds 0-2, for the comparison
# with published ASL-Citizen retrieval results (Section 9.5)
def asl_whole(arm):
    old = A.TARGETS
    A.TARGETS = ["asl_test"]
    try:
        vals = []
        for m, sc in (("hit@1", 1.0), ("hit@5", 1.0), ("hit@10", 1.0), ("mrr", 1.0)):
            g = grid(arm, "whole-xs")
            if g is None:
                return [PEND] * 4
            gg = A.grid(arm, "whole-xs", m, sc)
            vals.append(f"{gg.mean():.1f}" if m != "mrr" else f"{gg.mean():.2f}")
        return vals
    finally:
        A.TARGETS = old


C["asl_published"] = {lab: asl_whole(arm) for lab, arm in
                      (("Ours: S-G, SupCon", "S-G"), ("Ours: S-G, InfoNCE", "S-G~infonce"),
                       ("Ours: H-G separated, InfoNCE", "H-G^X~infonce"))}
# the same rows for the 4+1 protocol (four enrolled clips per sign), per target and mean
C["transfer_41"] = []
for lab, arm in TRANSFER:
    g = grid(arm, "4+1-xs")
    per = [PEND] * 6 if g is None else [f"{v:.1f}" for v in g.mean(0)]
    C["transfer_41"].append([lab, *per, ms(arm, "4+1-xs", sd=False)])

# Table 3: ablation grid, whole-population cross-signer Hit@1 (mean ± SD) and 1+1 (mean), seeds 0-2
C["ablation"] = []
for a in AGGS:
    for g in GEOS:
        arm = f"{g}-{a}"
        cells = [ms(arm + x + l, "whole-xs") for l in ("", "~infonce") for x in ("", "^X")]
        cells += [ms(arm + x + l, "1+1-xs", sd=False) for l in ("", "~infonce") for x in ("", "^X")]
        C["ablation"].append([AGGS[a], GEOS[g], *cells])

# Clip-length ablation (D10): S-G (SupCon, InfoNCE) and H-G^X (InfoNCE) at 32, 64 and 128 frames; whole-xs mean ± SD,
# 1+1 mean, per-target whole-xs means. "complete" is False while any run is missing (the manuscript then omits the table).
FRAMES_CFGS = [("S-G", "S-G, SupCon"), ("S-G~infonce", "S-G, InfoNCE"), ("H-G^X~infonce", "H-G separated, InfoNCE")]
_rows, _complete = [], True
for arm, lab in FRAMES_CFGS:
    for fr in (32, 64, 128):
        key = arm if fr == 64 else (arm.replace("~", f"#{fr}~") if "~" in arm else f"{arm}#{fr}")
        g = grid(key, "whole-xs")
        if g is None:
            _complete = False
            _rows.append([lab, str(fr), *([PEND] * 9)])
            continue
        # ASL-Citizen test (in-language) first, then the six targets, the six-target mean +- SD and the one-shot mean
        _rows.append([lab, str(fr), asl_test(key, "whole-xs"), *[f"{v:.1f}" for v in g.mean(0)],
                      ms(key, "whole-xs"), ms(key, "1+1-xs", sd=False)])
C["frames"] = {"complete": _complete, "rows": _rows}

# Per-target breakdown of the ablation grid: for each protocol, blocks (objective x encoder) of the 12 heads,
# per-target Hit@1 (mean over seeds 0-2) and the six-target mean (equals the Table cell without its SD)
def per_target(arm, proto):
    g = grid(arm, proto)
    return [PEND] * 7 if g is None else [f"{v:.1f}" for v in g.mean(0)] + [f"{g.mean():.1f}"]


C["ablation_targets"] = {}
for proto in ("whole-xs", "1+1-xs"):
    rows = []
    for l, lname in (("", "SupCon"), ("~infonce", "InfoNCE")):
        for x, xname in (("", "joint"), ("^X", "separated")):
            for a in AGGS:
                for g in GEOS:
                    rows.append([f"{lname}, {xname}", AGGS[a], GEOS[g], *per_target(f"{g}-{a}{x}{l}", proto)])
    C["ablation_targets"][proto] = rows

# The same rows unrounded (per-target means and six-target mean as floats): every difference quoted in the text
# is computed from these and rounded once, never from differences of the rounded table cells
# Unrounded per-target gaps of the reference encoder (S-G, SupCon, seeds 0-2) over angle DTW, for the supplementary text
C["gaps_dtw"] = {}
for proto in ("1+1-xs", "4+1-xs"):
    g_sg, g_dtw = grid("S-G", proto), grid("dtw-isa", proto)
    if g_sg is None or g_dtw is None:
        raise SystemExit(f"gaps_dtw: missing S-G or dtw-isa {proto}")
    C["gaps_dtw"][proto] = [float(v) for v in (g_sg.mean(0) - g_dtw.mean(0))]

C["ablation_raw"] = {}
for proto in ("whole-xs", "1+1-xs"):
    rows = []
    for l, lname in (("", "SupCon"), ("~infonce", "InfoNCE")):
        for x, xname in (("", "joint"), ("^X", "separated")):
            for a in AGGS:
                for g in GEOS:
                    gr = grid(f"{g}-{a}{x}{l}", proto)
                    if gr is None:
                        raise SystemExit(f"ablation_raw: missing {g}-{a}{x}{l} {proto}")
                    rows.append([f"{lname}, {xname}", AGGS[a], GEOS[g], *[float(v) for v in gr.mean(0)], float(gr.mean())])
    C["ablation_raw"][proto] = rows

# Per-target breakdown of the objective table (same four heads, four objectives)
C["objective_targets"] = {}
for proto in ("whole-xs", "1+1-xs"):
    rows = []
    for arm in ("S-G", "E-G", "H-G", "H-F"):
        for l, lname in (("~ce", "Cross-entropy"), ("", "SupCon"), ("~infonce", "InfoNCE"), ("~proxynca", "ProxyNCA++")):
            if l == "~ce" and arm not in ("S-G", "E-G"):
                continue
            rows.append([f"{GEOS[arm[0]]}, {AGGS[arm[2]].lower()}", lname, *per_target(arm + l, proto)])
    C["objective_targets"][proto] = rows

# Table 4: training objective (whole-population and 1+1, seeds 0-2)
C["objective"] = []
for arm in ("S-G", "E-G", "H-G", "H-F"):
    row = [f"{GEOS[arm[0]]}, {AGGS[arm[2]].lower()}"]
    for proto in ("whole-xs", "1+1-xs"):
        row += [ms(arm + l, proto) if (l != "~ce" or arm in ("S-G", "E-G")) else "–"   # CE run for S-G, E-G only
                for l in ("~ce", "", "~infonce", "~proxynca")]
    C["objective"].append(row)

# Table 5: comparison with published numbers under their protocols
def oraz(tags):
    """AUTSL reverse-dictionary protocol of Orazumbekov et al. (2026), eval_autsl_oraz.py: R@1, R@10, mAP"""
    vals = []
    for t in tags:
        f = os.path.join(ROOT, "runs", t, "autsl_oraz.json")
        if not os.path.exists(f):
            return [PEND] * 3
        vals.append(json.load(open(f)))
    out = []
    for k, sc in (("hit@1", 1), ("hit@10", 1), ("ap", 100)):
        v = np.array([x[k] * sc for x in vals])
        out.append(f"{v.mean():.1f}" if len(v) == 1 else f"{v.mean():.1f} ± {v.std(ddof=1):.1f}")
    return out


def whole(arm, t, metric="hit@1"):
    old = A.SEEDS
    A.SEEDS = (0, 1, 2)
    try:
        g = A.grid(arm, "whole", metric, 1.0)
    finally:
        A.SEEDS = old
    return PEND if g is None else f"{g[:, A.TARGETS.index(t)].mean():.1f}"


seeds = lambda tag: [f"{tag}_s{s}" for s in (0, 1, 2)]
AUT = "AUTSL, 4 gallery clips + 1 query per sign (Orazumbekov et al., 2026)"
C["prior"] = [
    [AUT, "Transformer, WLASL (published)", "3.5", "29.2", "9.1"],
    ["", "OpenHands SL-GCN, WLASL", *oraz(["baseline_openhands-slgcn"])],
    ["", "OpenHands ST-GCN, WLASL", *oraz(["baseline_openhands-stgcn"])],
    ["", "Untrained encoder", *oraz(["untrained_S-G_s0"])],
    ["", "Ours: S-G, SupCon", *oraz(seeds("S-G_u0"))],
    ["", "Ours: S-G, InfoNCE", *oraz(seeds("S-G_u0_Linfonce"))],
    ["", "Ours: S-G separated, SupCon", *oraz(seeds("S-G_u0_X"))],
    ["", "Ours: H-G separated, InfoNCE", *oraz(seeds("H-G_u0_Linfonce_X"))],
    ["LSA64, all clips, same signer allowed", "Sarkar et al. (2026), published", "97.1", "99.4", "–"],
    ["", "Ours: S-G, SupCon", whole("S-G", "lsa64"), whole("S-G", "lsa64", "hit@10"), "–"],
    ["", "Ours: H-G separated, InfoNCE", whole("H-G^X~infonce", "lsa64"), whole("H-G^X~infonce", "lsa64", "hit@10"), "–"],
    ["INCLUDE, all clips, same signer allowed", "Sarkar et al. (2026), published", "88.6", "97.6", "–"],
    ["", "Ours: S-G, SupCon", whole("S-G", "include"), whole("S-G", "include", "hit@10"), "–"],
    ["", "Ours: H-G separated, InfoNCE", whole("H-G^X~infonce", "include"), whole("H-G^X~infonce", "include", "hit@10"), "–"],
]

# numbers quoted in the text
C["n_runs"] = T["n_runs"]
C["confirm_transfer"] = T["confirmatory_transfer"]
C["occlusion"] = T["occlusion"]
C["d7"] = TD["d7_abs"]
C["d7_tests"] = TD["d7_tests"]
C["d6_tests"] = TD["d6_tests"]
json.dump(C, open(os.path.join(HERE, "tables_compact.json"), "w"), indent=1, ensure_ascii=False)
for k in ("transfer", "ablation", "objective", "prior"):
    print(k)
    for r in C[k]:
        print("  ", r)

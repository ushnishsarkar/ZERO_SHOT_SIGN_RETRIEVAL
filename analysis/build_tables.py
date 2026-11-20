"""Collect every number the manuscript tables need into analysis/tables.json.

Reads the runs directly (results.json / results_v2.json, history.jsonl,
cache metadata), so it can be re-run as the study progresses; cells with no
result yet are left empty. Seed handling: 3 seeds -> mean ± SD; fewer ->
mean with a marker († one seed, ‡ two seeds).

    python analysis/build_tables.py
"""
import glob
import json
import os
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "runs")
POPS = ["asl_test", "autsl", "slovo", "include", "lsa64", "wlpsl", "ssl"]
TARGETS = POPS[1:]
SHORT = {"asl_test": "ASL-Cit. test", "autsl": "AUTSL", "slovo": "Slovo", "include": "INCLUDE",
         "lsa64": "LSA64", "wlpsl": "WLPSL", "ssl": "SSL"}
GEOS = {"S": "Spherical", "E": "Euclidean", "H": "Hyperbolic"}
AGGS = {"G": "Global", "P": "Part (product)", "F": "Part (barycentre)", "T": "Part (token attn.)"}
ARMS = [g + "-" + a for a in AGGS for g in GEOS]  # grouped by aggregation
SEEDS = (0, 1, 2)


def load_results(run):
    for out in ("results_v2.json", "results.json"):
        f = os.path.join(RUNS, run, out)
        if os.path.exists(f):
            r = json.load(open(f))
            # DTW references are scored on the trial protocols of the targets only
            if "whole-xs" in r.get("asl_test", {}) or run.startswith("baseline_dtw"):
                return r
    return None


RES = {os.path.basename(d.rstrip("/")): load_results(os.path.basename(d.rstrip("/")))
       for d in glob.glob(os.path.join(RUNS, "*/"))}
RES = {k: v for k, v in RES.items() if v}


def run_name(arm, unif=0, margin=0, loss="supcon", seed=0):
    tag = f"{arm}_u{unif:g}" + (f"_m{margin:g}" if margin else "") + (f"_L{loss}" if loss != "supcon" else "")
    return f"{tag}_s{seed}"


def values(arm, pop, proto, metric="hit@1", **kw):
    out = []
    for s in SEEDS:
        r = RES.get(run_name(arm, seed=s, **kw))
        v = r and r.get(pop, {}).get(proto, {}).get(metric)
        if v is not None:
            out.append(v * (1 if metric.startswith("hit") else 100))
    return out


def fmt(v, sd=True):
    if not v:
        return ""
    m = np.mean(v)
    if len(v) >= 3:
        return f"{m:.1f} ± {np.std(v, ddof=1):.1f}" if sd else f"{m:.1f}"
    return f"{m:.1f}" + ("†" if len(v) == 1 else "‡")


def target_mean(arm, proto="whole-xs", metric="hit@1", **kw):
    """Mean over the six target datasets, per seed; only seeds with all six."""
    per_seed = []
    for s in SEEDS:
        r = RES.get(run_name(arm, seed=s, **kw))
        if r and all(proto in r.get(p, {}) and metric in r[p][proto] for p in TARGETS):
            per_seed.append(np.mean([r[p][proto][metric] for p in TARGETS]) * (1 if metric.startswith("hit") else 100))
    return per_seed


REFERENCE_ROWS = [("baseline_raw-all", "Raw keypoints, cosine", "(no learning)"),
                  ("baseline_raw-hands", "Raw hand keypoints, cosine", "(no learning)"),
                  ("baseline_dtw-ndtw", "nDTWpp (Jiang et al., 2025)", "(no learning)"),
                  ("baseline_dtw-isa", "Angle DTW (Dong, 2026)", "(no learning)"),
                  ("untrained_S-G_s0", "Untrained encoder", "(random init., S-G)")]


def main_table(proto, metric="hit@1", **kw):
    rows = []
    for run, lab1, lab2 in REFERENCE_ROWS:
        u = RES.get(run)
        if not u:
            continue
        cells = [f"{u[p][proto][metric] * (1 if metric.startswith('hit') else 100):.1f}"
                 if proto in u.get(p, {}) and metric in u[p][proto] else "" for p in POPS]
        if any(cells):   # DTW references exist only for the trial protocols
            rows.append([lab1, lab2] + cells)
    for arm in ARMS:
        g, a = arm.split("-")
        rows.append([f"{GEOS[g]}", AGGS[a]] + [fmt(values(arm, p, proto, metric, **kw)) for p in POPS])
    return rows


T = {}
# ---------------------------------------------------------------- datasets
LANG = {"asl": ("ASL-Citizen", "American SL", "USA"), "autsl": ("AUTSL", "Turkish SL", "Turkey"),
        "slovo": ("Slovo", "Russian SL", "Russia"), "include": ("INCLUDE", "Indian SL", "India"),
        "lsa64": ("LSA64", "Argentinian SL", "Argentina"), "wlpsl": ("WLPSL", "Pakistani SL", "Pakistan"),
        "ssl": ("SSL", "Sri Lankan SL", "Sri Lanka")}
FPS = {"asl": "15–60 (mostly 30)", "autsl": "30", "slovo": "30", "include": "25", "lsa64": "59.94",
       "wlpsl": "30 / 120", "ssl": "10"}
ROLE = {"asl": "Source (train / val / test)", "autsl": "Target", "slovo": "Target", "include": "Target",
        "lsa64": "Target", "wlpsl": "Target", "ssl": "Target"}
ds = []
for n in LANG:
    meta = json.load(open(os.path.join(ROOT, "cache", f"{n}_meta.json")))
    if n == "slovo":
        meta = [m for m in meta if m["label"] != "no_event"]
    L = np.array([m["length"] for m in meta])
    per = np.array(list(Counter(m["label"] for m in meta).values()))
    sig = {m["signer"] for m in meta if m["signer"] is not None}
    ds.append([LANG[n][0], LANG[n][1], f"{len(meta):,}", f"{len(per):,}", str(len(sig)) if sig else "n/a",
               f"{int(np.median(per))} ({per.min()}–{per.max()})", FPS[n], f"{int(np.median(L))} ({L.min()}–{L.max()})",
               ROLE[n]])
T["datasets"] = ds
det = json.load(open(os.path.join(HERE, "detection.json")))
T["detection"] = [[LANG[n][0]] + [f"{det[n][k]:.1f}" for k in
                  ("frames_body", "frames_left", "frames_right", "clips_no_left", "clips_no_right")] for n in LANG]

# ------------------------------------------------- populations / protocols
ref = RES.get("H-P_u0_s0")
pops = []
for p in POPS:
    meta = json.load(open(os.path.join(ROOT, "cache", {"asl_test": "asl"}.get(p, p) + "_meta.json")))
    if p == "asl_test":
        meta = [m for m in meta if m["split"] == "test"]
    if p == "slovo":
        meta = [m for m in meta if m["label"] != "no_event"]
    cnt = Counter(m["label"] for m in meta)
    N = len(meta)
    chance_whole = np.mean([(cnt[m["label"]] - 1) / (N - 1) for m in meta]) * 100
    nq = lambda proto: int(ref[p][proto]["n_queries"]) if ref and proto in ref.get(p, {}) else None
    c41, c11 = nq("4+1"), nq("1+1")
    native = {"autsl": "test → train", "slovo": "test → train", "include": "signer-disjoint query → gallery"}
    pops.append([SHORT[p], f"{N:,}", f"{chance_whole:.2f}", native.get(p, "–"),
                 f"{c41}" if c41 else "", f"{100 / c41:.2f}" if c41 else "",
                 f"{c11}" if c11 else "", f"{100 / c11:.2f}" if c11 else "", "31", "3.23",
                 "yes" if p not in ("wlpsl", "ssl") else "no (signer-uncontrolled)"])
T["populations"] = pops

# ---------------------------------------------------------------- results
T["main_whole_xs"] = main_table("whole-xs")
T["main_41_xs"] = main_table("4+1-xs")
T["main_11_xs"] = main_table("1+1-xs")
T["main_31w11_xs"] = main_table("31w-1+1-xs")
T["mapr_whole_xs"] = main_table("whole-xs", "map@r")
T["app_whole"] = main_table("whole")
T["app_31w41_xs"] = main_table("31w-4+1-xs")
T["app_mrr_41_xs"] = main_table("4+1-xs", "mrr")
T["app_map_whole_xs"] = main_table("whole-xs", "map")
T["dict_xs_r5"] = main_table("dict-xs", "hit@5")
T["dict_xs_dcg"] = main_table("dict-xs", "dcg")
T["dict_native"] = []
for arm in ARMS:
    g, a_ = arm.split("-")
    row = [GEOS[g], AGGS[a_]]
    for p_ in ("autsl", "slovo", "include"):
        row += [fmt(values(arm, p_, "dict-native", m)) for m in ("hit@1", "hit@5", "dcg")]
    T["dict_native"].append(row)
T["app_native"] = [[r[0], r[1]] + [fmt(values(a, p, "native")) if True else "" for p in ("autsl", "slovo", "include")]
                   for r, a in zip(main_table("native")[-len(ARMS):], ARMS)]

# loss ablation: geometry x loss rows, aggregation columns, mean of six targets
T["loss"] = [[GEOS[g], loss] + [fmt(target_mean(f"{g}-{a}", loss=loss)) for a in AGGS]
             for g in GEOS for loss in ("supcon", "infonce", "proxynca")]

# global vs part encoders
gp = []
for g in GEOS:
    means = {a: target_mean(f"{g}-{a}") for a in AGGS}
    row = [GEOS[g]] + [fmt(means[a]) for a in AGGS]
    for a in "PFT":
        n = min(len(means["G"]), len(means[a]))
        row.append(f"{np.mean(np.array(means[a][:n]) - np.array(means['G'][:n])):+.1f}" if n else "")
    gp.append(row)
T["global_part"] = gp

# uniformity
T["unif"] = []
for arm in ARMS:
    g, a = arm.split("-")
    v0, v1 = target_mean(arm), target_mean(arm, unif=0.1)
    n = min(len(v0), len(v1))
    T["unif"].append([GEOS[g], AGGS[a], fmt(v0), fmt(v1),
                      f"{np.mean(np.array(v1[:n]) - np.array(v0[:n])):+.1f}" if n else ""])

# Geo-Sign components
gs = [("Spherical global (S-G), SupCon", "S-G", {}),
      ("+ hyperbolic Fréchet regulariser (G-R, α = 0.7, margin 0.3)", "G-R", {"margin": 0.3}),
      ("Hyperbolic barycentre (H-F)", "H-F", {}),
      ("Hyperbolic token attention (H-T), no margin", "H-T", {}),
      ("Hyperbolic token attention (H-T), margin 0.3", "H-T", {"margin": 0.3})]
T["geosign"] = [[lab] + [fmt(values(arm, p, "whole-xs", **kw)) for p in POPS] for lab, arm, kw in gs]

# diagnostics at the selected epoch, seed 0
diag = []
for arm in ["H-G", "H-P", "H-F", "H-T", "E-G", "E-P", "E-F", "E-T", "S-F", "S-T"]:
    run = run_name(arm)
    if arm == "H-T" and run not in RES:
        run = run_name(arm, margin=0.3)
    f = os.path.join(RUNS, run, "history.jsonl")
    if not os.path.exists(f) or run not in RES:
        diag.append([arm] + [""] * 7)
        continue
    h = [json.loads(l) for l in open(f)]
    e = h[RES[run]["best_epoch"]] if RES[run]["best_epoch"] < len(h) else max(h, key=lambda x: x["val_hit@1"])
    r3 = lambda k: " / ".join(f"{x:.2f}" for x in e[k]) if k in e and len(e[k]) == 3 else (f"{e[k][0]:.2f}" if k in e else "–")
    diag.append([arm + (" (m 0.3)" if "_m0.3" in run else ""), str(e["epoch"]), f"{e['val_hit@1']:.1f}",
                 f"{e['c']:.2f}" if "c" in e else "–", r3("radius"), r3("weights"), r3("attn_entropy"),
                 f"{e['tau']:.3f}"])
T["diag"] = diag

# test-time part occlusion: mean over six targets (and ASL test), per seed then mean ± SD
CONDS = ["full", "no_hands", "no_body", "no_left", "no_right"]
occ = []
for arm in ARMS:
    g, a_ = arm.split("-")
    row_t, row_a = [], []
    for c in CONDS:
        vt, va = [], []
        for s in SEEDS:
            f = os.path.join(RUNS, run_name(arm, seed=s), "occlusion.json")
            if os.path.exists(f):
                o = json.load(open(f))
                vt.append(np.mean([o[c][p]["hit@1"] for p in TARGETS]))
                va.append(o[c]["asl_test"]["hit@1"])
        row_t.append(fmt(vt)); row_a.append(fmt(va))
    occ.append([GEOS[g], AGGS[a_]] + row_t + [row_a[0], row_a[1], row_a[2]])
T["occlusion"] = occ

# pre-specified confirmatory analysis (analysis/analysis.py)
af = os.path.join(HERE, "analysis.json")
T["confirmatory"] = []
if os.path.exists(af):
    an = json.load(open(af))
    for fam, lab in (("geometry/primary", "Hit@1"), ("geometry/co-primary", "MAP@R")):
        for r in an.get(fam, {}).get("rows", []):
            if r["status"] != "done":
                T["confirmatory"].append([lab, f"{r['a']} vs {r['b']}", "", "", "", "", "pending"])
            else:
                T["confirmatory"].append([lab, f"{r['a']} vs {r['b']}", f"{r['mean_diff']:+.2f}",
                    f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]", f"{r['p_holm']:.3g}",
                    f"{r['datasets_positive']}/6", r["claim"]])

# capacity-matched global vs part (dimension sweep): P at D per part vs G at 3D
T["capacity"] = []
if os.path.exists(af):
    for fam, lab in (("capacity/primary", "Hit@1"), ("capacity/co-primary", "MAP@R")):
        for r in an.get(fam, {}).get("rows", []):
            name = f"{r['a'].replace('@', ' D=')} vs {r['b'].replace('@', ' D=')}"
            T["capacity"].append([lab, name, "", "", "", "", "pending"] if r["status"] != "done" else
                                 [lab, name, f"{r['mean_diff']:+.2f}", f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]",
                                  f"{r['p_holm']:.3g}", f"{r['datasets_positive']}/6", r["claim"]])

# loss contrasts (plan RQ loss): InfoNCE / ProxyNCA++ vs SupCon within each arm
LOSS_LABEL = {"infonce": "InfoNCE", "proxynca": "ProxyNCA++"}
T["loss_confirm"] = []
if os.path.exists(af):
    for fam, lab in (("loss/primary", "Hit@1"), ("loss/co-primary", "MAP@R")):
        for r in an.get(fam, {}).get("rows", []):
            arm, loss = r["a"].split("~")
            name = f"{arm} {LOSS_LABEL[loss]} vs SupCon"
            T["loss_confirm"].append([lab, name, "", "", "", "", "pending"] if r["status"] != "done" else
                                     [lab, name, f"{r['mean_diff']:+.2f}", f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]",
                                      f"{r['p_holm']:.3g}", f"{r['datasets_positive']}/6", r["claim"]])

# deviation D4: geometry (RQ2) and part-vs-global (RQ3) families with every arm trained with InfoNCE
T["infonce_confirm"] = []
if os.path.exists(af):
    for fam, lab in (("geometry_infonce/primary", "Hit@1"), ("part_vs_global_infonce/primary", "Hit@1"),
                     ("geometry_infonce/co-primary", "MAP@R"), ("part_vs_global_infonce/co-primary", "MAP@R")):
        for r in an.get(fam, {}).get("rows", []):
            name = f"{r['a'].split('~')[0]} vs {r['b'].split('~')[0]}"
            T["infonce_confirm"].append([lab, name, "", "", "", "", "pending"] if r["status"] != "done" else
                                        [lab, name, f"{r['mean_diff']:+.2f}", f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]",
                                         f"{r['p_holm']:.3g}", f"{r['datasets_positive']}/6", r["claim"]])

# deviation D3: InfoNCE vs SupCon on S-G at each temperature initialisation, then best vs best
T["tau_confirm"] = []
if os.path.exists(af):
    for fam in ("tau/primary", "tau_best/primary"):
        res = an.get(fam, {})
        for r in res.get("rows", []):
            if fam == "tau/primary":
                name = f"S-G InfoNCE vs SupCon, τ init {r['a'].split('%')[1]}"
            else:
                sel = res.get("selected_tau", {})
                name = f"S-G InfoNCE (τ {sel.get('infonce', '?')}) vs SupCon (τ {sel.get('supcon', '?')}), best vs best"
            T["tau_confirm"].append(["Hit@1", name, "", "", "", "", "pending"] if r["status"] != "done" else
                                    ["Hit@1", name, f"{r['mean_diff']:+.2f}", f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]",
                                     f"{r['p_holm']:.3g}", f"{r['datasets_positive']}/6", r["claim"]])

# pre-specified transfer contrasts (plan deviation D1): S-G minus each reference
REF_LABEL = {"raw-all": "Raw keypoints", "raw-hands": "Raw hand keypoints", "untrained": "Untrained encoder",
             "dtw-ndtw": "nDTWpp", "dtw-isa": "Angle DTW"}
T["confirmatory_transfer"] = []
if os.path.exists(af):
    for r in an.get("transfer/primary", {}).get("rows", []):
        lab = [r["protocol"], REF_LABEL[r["b"]]]
        T["confirmatory_transfer"].append(lab + (["", "", "", "", "pending"] if r["status"] != "done" else
            [f"{r['mean_diff']:+.1f}", f"[{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]", f"{r['p_holm']:.3g}",
             f"{r['datasets_positive']}/6", r["claim"]]))

# AUTSL one-shot under the protocol of Vandendriessche et al. (2025): eval_oneshot_vdd.py
T["oneshot_vdd"] = []
for arm, lab in (("S-G", "Spherical, global (S-G)"), ("H-F", "Hyperbolic, part barycentre (H-F)")):
    rs = [json.load(open(f)) for f in (os.path.join(RUNS, run_name(arm, seed=sd), "oneshot_vdd.json") for sd in SEEDS)
          if os.path.exists(f)]
    if rs:
        r1, mrr = [r["recall@1"] for r in rs], [100 * r["mrr"] for r in rs]
        T["oneshot_vdd"].append([lab, fmt(r1), fmt(mrr), str(len(rs))])

# significance (filled once three seeds exist)
sig = []
for a in AGGS:
    for g1, g2 in (("H", "E"), ("H", "S"), ("E", "S")):
        v1, v2 = target_mean(f"{g1}-{a}"), target_mean(f"{g2}-{a}")
        ok = len(v1) == 3 and len(v2) == 3
        sig.append([AGGS[a], f"{GEOS[g1]} vs {GEOS[g2]}",
                    f"{np.mean(np.array(v1) - np.array(v2)):+.2f}" if ok else "", "", ""])
T["significance"] = sig

# ---------------------------------------------------------------- status
def count(pattern):
    return sum(1 for r in RES if r.endswith(tuple(f"_s{s}" for s in SEEDS)) and pattern(r))
st = {
    "A": count(lambda r: "_u0_s" in r and r.split("_")[0] in ARMS),
    "B": count(lambda r: "_Linfonce_" in r or "_Lproxynca_" in r),
    "C": count(lambda r: "_u0.1_s" in r and r.split("_")[0] in ARMS),
    "D": count(lambda r: "_u0_m0.3_s" in r),
}
T["status"] = st
T["n_runs"] = len(RES)
json.dump(T, open(os.path.join(HERE, "tables.json"), "w"), indent=1, ensure_ascii=False)
print("runs with results:", len(RES), "status:", st)

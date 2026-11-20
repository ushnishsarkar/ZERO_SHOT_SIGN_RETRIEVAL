"""Confirmatory analysis exactly as pre-specified in the analysis plan.

    python analysis/analysis.py            # writes analysis/analysis.json, prints a summary

Contrasts use the paired differences over (seed, target dataset); a contrast
is evaluated only when both arms have all three seeds on all six targets,
otherwise it is reported as pending.
"""
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "runs")
TARGETS = ["autsl", "slovo", "include", "lsa64", "wlpsl", "ssl"]
SEEDS = (0, 1, 2)
ENDPOINTS = {"primary": ("whole-xs", "hit@1", 1.0), "co-primary": ("whole-xs", "map@r", 100.0)}
N_BOOT = 10_000
PRACTICAL = 0.5  # points


def load(run):
    for out in ("results_v2.json", "results.json"):
        f = os.path.join(RUNS, run, out)
        if os.path.exists(f):
            r = json.load(open(f))
            # DTW references are scored on the trial protocols of the targets only
            if "whole-xs" in r.get("asl_test", {}) or run.startswith("baseline_dtw"):
                return r
    return None


def run_name(arm, seed, unif=0, margin=0, loss="supcon", dim=128, tau=0.1, frames=64):
    tag = f"{arm}_u{unif:g}" + (f"_m{margin:g}" if margin else "") + (f"_L{loss}" if loss != "supcon" else "")
    return tag + (f"_D{dim}" if dim != 128 else "") + (f"_T{tau:g}" if tau != 0.1 else "") + (f"_F{frames}" if frames != 64 else "") + f"_s{seed}"


# deterministic references: one run, paired with every seed (plan deviation D1)
REFERENCES = {"raw-all": "baseline_raw-all", "raw-hands": "baseline_raw-hands", "untrained": "untrained_S-G_s0",
              "dtw-ndtw": "baseline_dtw-ndtw", "dtw-isa": "baseline_dtw-isa"}  # DTW added in deviation D2


def grid(arm, proto, metric, scale, **kw):
    """[seed, target] array, or None if any cell is missing."""
    out = np.full((len(SEEDS), len(TARGETS)), np.nan)
    if "%" in arm:  # "S-G~infonce%0.05": temperature initialised at 0.05 (deviation D3)
        arm, tau = arm.split("%")
        kw = {**kw, "tau": float(tau)}
    if "~" in arm:  # "S-G~infonce": arm trained with another loss (RQ loss)
        arm, loss = arm.split("~")
        kw = {**kw, "loss": loss}
    if "@" in arm:  # "S-P@8": arm at embedding dimension 8 (dimension sweep)
        arm, dim = arm.split("@")
        kw = {**kw, "dim": int(dim)}
    if "#" in arm:  # "S-G#32": arm trained with clips resampled to 32 frames (clip-length ablation, D10)
        arm, frames = arm.split("#")
        kw = {**kw, "frames": int(frames)}
    for i, s in enumerate(SEEDS):
        r = load(REFERENCES[arm] if arm in REFERENCES else run_name(arm, s, **kw))
        for j, t in enumerate(TARGETS):
            v = r and r.get(t, {}).get(proto, {}).get(metric)
            if v is not None:
                out[i, j] = v * scale
    return None if np.isnan(out).any() else out


def boot_ci(d, rng):
    """Crossed bootstrap over seeds and datasets of the mean paired difference."""
    ns, nt = d.shape
    si = rng.integers(0, ns, (N_BOOT, ns))
    ti = rng.integers(0, nt, (N_BOOT, nt))
    means = np.array([d[np.ix_(a, b)].mean() for a, b in zip(si, ti)])
    return np.percentile(means, [2.5, 97.5])


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def contrast_family(pairs, proto, metric, scale, label_kw=None, **kw):
    """pairs are (a, b) or (a, b, protocol); Holm runs over the whole family"""
    rng = np.random.default_rng(0)
    rows = []
    for pair in pairs:
        a, b, pr = pair if len(pair) == 3 else (*pair, proto)
        ga, gb = grid(a, pr, metric, scale, **kw), grid(b, pr, metric, scale, **kw)
        if ga is None or gb is None:
            rows.append({"a": a, "b": b, "protocol": pr, "status": "pending"})
            continue
        d = ga - gb
        p = wilcoxon(d.ravel()).pvalue if np.any(d != 0) else 1.0
        lo, hi = boot_ci(d, rng)
        rows.append({"a": a, "b": b, "protocol": pr, "status": "done", "mean_diff": float(d.mean()), "ci": [float(lo), float(hi)],
                     "p": float(p), "datasets_positive": int((d.mean(0) > 0).sum()),
                     "per_dataset": dict(zip(TARGETS, d.mean(0).round(3).tolist()))})
    done = [r for r in rows if r["status"] == "done"]
    if done:
        for r, q in zip(done, holm(np.array([r["p"] for r in done]))):
            r["p_holm"] = float(q)
            r["claim"] = ("a > b" if q < 0.05 and r["ci"][0] > 0 and r["datasets_positive"] >= 5 else
                          "b > a" if q < 0.05 and r["ci"][1] < 0 and r["datasets_positive"] <= 1 else
                          "no practical difference" if -PRACTICAL < r["ci"][0] and r["ci"][1] < PRACTICAL else
                          "inconclusive")
    # Holm is applied to the evaluated contrasts only; the family is complete
    # (and the correction final) once no contrast is pending
    return {"complete": all(r["status"] == "done" for r in rows), "rows": rows}


GEOMETRY = [(f"{g1}-{a}", f"{g2}-{a}") for a in "GPFT" for g1, g2 in (("H", "E"), ("H", "S"), ("E", "S"))]
PART = [(f"{g}-{a}", f"{g}-G") for g in "SEH" for a in "PFT"]
LOSS_ARMS = [f"{g}-{a}" for a in "GPFT" for g in "SEH"]
TRANSFER = [("S-G", ref, pr) for pr in ("1+1-xs", "4+1-xs") for ref in REFERENCES]
# plan RQ loss: InfoNCE and ProxyNCA++ vs SupCon within each arm, Holm over the 24 contrasts
LOSS = [(f"{a}~{l}", a) for a in LOSS_ARMS for l in ("infonce", "proxynca")]
# capacity-matched global vs part (plan, RQ2): P at D per part (3D in total) vs G at 3D
CAPACITY = [(f"{g}-P@{d}", f"{g}-G@{3 * d}") for g in "SEH" for d in (8, 32, 128)]

# deviation D3: InfoNCE - SupCon on S-G at each temperature initialisation, Holm over the 3
TAU_INITS = (0.05, 0.1, 0.2)
TAU = [(f"S-G~infonce%{t:g}", f"S-G%{t:g}") for t in TAU_INITS]


def tau_best_vs_best(proto, metric, scale):
    """D3 step 2: each loss at its tau init with the higher three-seed mean
    (selected on the test endpoint, favouring both losses equally), one contrast."""
    best = {}
    for name, arm in (("infonce", "S-G~infonce"), ("supcon", "S-G")):
        means = {t: grid(f"{arm}%{t:g}", proto, metric, scale) for t in TAU_INITS}
        if any(g is None for g in means.values()):
            return {"complete": False, "rows": [{"a": "infonce(best)", "b": "supcon(best)", "status": "pending"}]}
        best[name] = max(TAU_INITS, key=lambda t: means[t].mean())
    res = contrast_family([(f"S-G~infonce%{best['infonce']:g}", f"S-G%{best['supcon']:g}")], proto, metric, scale)
    res["selected_tau"] = best
    return res


SWEEP_DIMS = {"G": (24, 96, 128, 384), "P": (8, 32, 128, 256)}


def dim_trend(proto, metric, scale):
    """Plan: geometry gap vs log D, seed-level OLS (points = seed x D, gap
    averaged over the six targets); descriptive unless the slope CI excludes 0."""
    from scipy.stats import t as student_t
    rows = []
    for agg, dims in SWEEP_DIMS.items():
        for g1, g2 in (("H", "E"), ("H", "S")):
            xs, ys = [], []
            for d in dims:
                ga, gb = grid(f"{g1}-{agg}@{d}", proto, metric, scale), grid(f"{g2}-{agg}@{d}", proto, metric, scale)
                if ga is None or gb is None:
                    break
                xs += [np.log(d)] * len(SEEDS)
                ys += (ga - gb).mean(1).tolist()
            else:
                x, y = np.array(xs), np.array(ys)
                X = np.stack([np.ones_like(x), x], 1)
                beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
                dof = len(y) - 2
                se = np.sqrt(((y - X @ beta) ** 2).sum() / dof * np.linalg.inv(X.T @ X)[1, 1])
                h = student_t.ppf(0.975, dof) * se
                rows.append({"a": f"{g1}-{agg}", "b": f"{g2}-{agg}", "status": "done", "dims": list(dims),
                             "slope_per_log_d": float(beta[1]), "ci": [float(beta[1] - h), float(beta[1] + h)],
                             "gap_by_dim": {str(d): float(np.mean(y[i * len(SEEDS):(i + 1) * len(SEEDS)])) for i, d in enumerate(dims)},
                             "claim": "trend" if (beta[1] - h > 0 or beta[1] + h < 0) else "no trend (descriptive)"})
                continue
            rows.append({"a": f"{g1}-{agg}", "b": f"{g2}-{agg}", "status": "pending"})
    return {"complete": all(r["status"] == "done" for r in rows), "rows": rows}


if __name__ == "__main__":
    out = {"transfer/primary": contrast_family(TRANSFER, None, "hit@1", 1.0)}
    for name, (proto, metric, scale) in ENDPOINTS.items():
        out[f"geometry/{name}"] = contrast_family(GEOMETRY, proto, metric, scale)
        out[f"part_vs_global/{name}"] = contrast_family(PART, proto, metric, scale)
        out[f"capacity/{name}"] = contrast_family(CAPACITY, proto, metric, scale)
        out[f"dim_trend/{name}"] = dim_trend(proto, metric, scale)
        out[f"loss/{name}"] = contrast_family(LOSS, proto, metric, scale)
        # deviation D4: the RQ1 and RQ2 families with every arm trained with InfoNCE (post hoc robustness)
        out[f"geometry_infonce/{name}"] = contrast_family([(f"{a}~infonce", f"{b}~infonce") for a, b in GEOMETRY], proto, metric, scale)
        out[f"part_vs_global_infonce/{name}"] = contrast_family([(f"{a}~infonce", f"{b}~infonce") for a, b in PART], proto, metric, scale)
    # D3 is fixed on the primary endpoint only
    out["tau/primary"] = contrast_family(TAU, *ENDPOINTS["primary"])
    out["tau_best/primary"] = tau_best_vs_best(*ENDPOINTS["primary"])
    json.dump(out, open(os.path.join(HERE, "analysis.json"), "w"), indent=1)
    for fam, res in out.items():
        n_done = sum(r["status"] == "done" for r in res["rows"])
        print(f"\n## {fam}: {n_done}/{len(res['rows'])} contrasts evaluable"
              + ("" if res["complete"] else " (family incomplete: Holm correction not final)"))
        for r in res["rows"]:
            if r["status"] == "done" and "slope_per_log_d" in r:
                print(f"  {r['a']} - {r['b']} vs log D: slope {r['slope_per_log_d']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] "
                      f"gaps {r['gap_by_dim']} -> {r['claim']}")
            elif r["status"] == "done":
                print(f"  {r['a']} vs {r['b']} [{r['protocol']}]: Δ {r['mean_diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] "
                      f"p={r['p']:.3g} holm={r['p_holm']:.3g} +{r['datasets_positive']}/6 -> {r['claim']}")

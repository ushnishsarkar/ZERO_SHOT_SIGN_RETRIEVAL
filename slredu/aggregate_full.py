"""Aggregate by_signer_seed.csv (189 rows of integer counts) into the summary, table and paired contrasts. Standard library only.

    python aggregate.py [--dir folder containing by_signer_seed.csv]
        -> summary.csv, table.tex, contrasts.csv, leave_one_fold_out.csv in the same folder

Rate = hits / queries within signer and seed; then the 21 signers equally; then the three seeds equally. SD is the sample SD (n - 1)
of the three seed values. All means and differences use exact rational arithmetic; rounding happens only on output.
"""
import argparse
import csv
import os
from fractions import Fraction as Fr
from statistics import stdev

M = ["H-G", "LF4", "Joint-H"]
METRIC = [("hit1_count", "Hit@1"), ("v5_count", "Video Hit@5"), ("v10_count", "Video Hit@10"), ("g5_count", "Gloss Hit@5"), ("g10_count", "Gloss Hit@10")]
PAIRS = [("H-G", "LF4"), ("LF4", "Joint-H"), ("H-G", "Joint-H")]
mean = lambda v: sum(v, Fr(0)) / len(v)

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=".")
d = ap.parse_args().dir
rows = list(csv.DictReader(open(os.path.join(d, "by_signer_seed.csv"))))
R, fold, nq = {}, {}, {}
for r in rows:
    s, g, n = int(r["seed"]), int(r["signer_code"]), int(r["n_queries"])
    assert fold.setdefault(g, int(r["fold"])) == int(r["fold"]) and nq.setdefault(g, n) == n
    c = [int(r[k]) for k, _ in METRIC]
    assert 0 <= c[0] <= c[1] <= c[2] <= n and c[0] <= c[3] <= c[4] <= n and c[1] <= c[3] and c[2] <= c[4]
    for (k, name), v in zip(METRIC, c):
        assert (r["model"], s, g, name) not in R
        R[r["model"], s, g, name] = Fr(100 * v, n)
G, S, F = sorted(fold), (0, 1, 2), sorted(set(fold.values()))
assert len(rows) == 189 and len(R) == 945 and len(G) == 21 and len(F) == 7 and sum(nq.values()) == 7549

seed = {(m, s, k): mean([R[m, s, g, k] for g in G]) for m in M for s in S for _, k in METRIC}


def write(name, header, body):
    with open(os.path.join(d, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(body)


f6 = lambda v: f"{float(v):.6f}"
summ = {(m, k): (mean([seed[m, s, k] for s in S]), stdev([float(seed[m, s, k]) for s in S])) for m in M for _, k in METRIC}
write("summary.csv", ["model", "metric", "mean", "sample_sd", "seed0", "seed1", "seed2"],
      [[m, k, f6(summ[m, k][0]), f6(summ[m, k][1])] + [f6(seed[m, s, k]) for s in S] for m in M for _, k in METRIC])
tex = [r"\begin{tabular}{lrrrrr}", r"\toprule", "Model & " + " & ".join(k for _, k in METRIC) + r" \\", r"\midrule"]
tex += [m + " & " + " & ".join(f"{float(summ[m, k][0]):.2f} ({summ[m, k][1]:.2f})" for _, k in METRIC) + r" \\" for m in M]
open(os.path.join(d, "table.tex"), "w").write("\n".join(tex + [r"\bottomrule", r"\end{tabular}"]) + "\n")

C, L = [], []
for k in ("Hit@1", "Gloss Hit@5"):
    D = {(a, b): {(s, g): R[a, s, g, k] - R[b, s, g, k] for s in S for g in G} for a, b in PAIRS}
    assert all(D[PAIRS[0]][c] + D[PAIRS[1]][c] == D[PAIRS[2]][c] for c in D[PAIRS[0]])          # exact, all 63 cells
    print(k)
    for a, b in PAIRS:
        x, nm = D[a, b], f"{a} minus {b}"
        sd = [mean([x[s, g] for g in G]) for s in S]
        sg = {g: mean([x[s, g] for s in S]) for g in G}
        wtl = [sum(v > 0 for v in sg.values()), sum(v == 0 for v in sg.values()), sum(v < 0 for v in sg.values())]
        lo = {f: [mean([x[s, g] for g in G if fold[g] != f]) for s in S] for f in F}
        C.append([nm, k, "overall", "", "", "", f6(mean(sd)), *wtl])
        C += [[nm, k, "seed", s, "", "", f6(sd[s]), "", "", ""] for s in S]
        C += [[nm, k, "signer", "", g, fold[g], f6(sg[g]), "", "", ""] for g in G]
        L += [[nm, k, f, f6(mean(v)), *map(f6, v)] for f, v in lo.items()]
        e = [float(mean(v)) for v in lo.values()]
        print(f"  {nm:20s} {float(mean(sd)):+.2f}  seeds {' '.join(f'{float(v):+.2f}' for v in sd)}  W/T/L {wtl}  signers "
              f"{float(min(sg.values())):+.2f}..{float(max(sg.values())):+.2f}  LOFO {min(e):+.2f}..{max(e):+.2f}")
write("contrasts.csv", ["contrast", "metric", "level", "seed", "signer_code", "fold", "difference_pp", "signer_wins", "signer_ties", "signer_losses"], C)
write("leave_one_fold_out.csv", ["contrast", "metric", "omitted_fold", "difference_pp", "seed0", "seed1", "seed2"], L)

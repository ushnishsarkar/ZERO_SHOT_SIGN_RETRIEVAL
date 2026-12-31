"""Task B tables from by_draw_cells.csv.gz and by_signer_seed.csv (hit counts, and sums of reciprocal rank and average precision).
    python aggregate.py --dir <folder with the two files>    needs numpy and pandas
Units: signers equally for all_queries, folds equally for one_query_per_sign; then training seeds. Everything in % or percentage points."""
import argparse, numpy as np, pandas as pd
a = argparse.ArgumentParser(); a.add_argument("--dir", default="."); d = a.parse_args().dir
M = ["H-G", "LF4", "Joint-H"]; PAIR = [("H-G", "LF4"), ("LF4", "Joint-H"), ("H-G", "Joint-H")]
K = {"hit1": "Hit@1", "hit5": "Hit@5", "hit10": "Hit@10", "rr": "MRR", "ap": "mAP", "gloss5": "Gloss Hit@5", "gloss10": "Gloss Hit@10"}; PR = ["all_queries", "one_query_per_sign"]
C = pd.read_csv(f"{d}/by_draw_cells.csv.gz"); G = pd.read_csv(f"{d}/by_signer_seed.csv")
for k in K: C[k] = 100 * C[k] / C.n; G[k] = 100 * G[k] / G.n
S, X, L = [], [], []; name = lambda r: f"{r}+1"
for p in PR:
    for r in (1, 4):
        c = C[(C.protocol == p) & (C.references == r)]; unit = "signer_code" if p == PR[0] else "fold"
        g = G[(G.protocol == p) & (G.references == r)]; fo = g.groupby("signer_code").fold.first()
        for k, kn in K.items():
            T = c.pivot_table(index=["draw", unit], columns=["model", "seed"], values=k)            # rows draw x unit
            ufold = {u: (fo[u] if unit == "signer_code" else u) for u in T.index.get_level_values(1)}
            U = T.groupby(level=1).mean(); W = T.groupby(level=0).mean()                              # unit means, draw means
            sg = g.pivot_table(index="signer_code", columns=["model", "seed"], values=k)
            for m in M:
                v = U[m].mean(); S.append([p, name(r), m, kn, v.mean(), v.std(ddof=1), *v, W[m].mean(axis=1).std(ddof=1)])
            D = {}
            for x, y in PAIR:
                u = U[x] - U[y]; w = (W[x] - W[y]).mean(axis=1); q = sg[x] - sg[y]; sm = q.mean(axis=1); se = u.mean(); D[x, y] = u; h = [f"{x} minus {y}", p, name(r), kn]
                wtl = [int((sm > 1e-9).sum()), int((sm.abs() <= 1e-9).sum()), int((sm < -1e-9).sum())]
                X.append([*h, "overall", "", "", "", se.mean(), *wtl, w.std(ddof=1), int((w > 1e-9).sum())])
                X += [[*h, "seed", s, "", "", se[s], "", "", "", "", ""] for s in range(3)]
                X += [[*h, "signer", "", i, fo[i], sm[i], "", "", "", "", ""] for i in sm.index]
                for f in range(1, 8):
                    e = u[[ufold[i] != f for i in u.index]].mean(); L.append([*h, f, e.mean(), *e])
            assert np.abs(D[PAIR[0]] + D[PAIR[1]] - D[PAIR[2]]).max().max() < 1e-9
w = lambda f, h, b: pd.DataFrame(b, columns=h).to_csv(f"{d}/{f}", index=False, float_format="%.8f")
w("summary.csv", ["protocol", "setting", "model", "metric", "mean", "seed_sd", "seed0", "seed1", "seed2", "gallery_draw_sd"], S)
w("contrasts.csv", ["contrast", "protocol", "setting", "metric", "level", "seed", "signer_code", "fold", "difference_pp", "signer_wins", "signer_ties", "signer_losses", "gallery_draw_sd", "draws_positive_of_100"], X)
w("leave_one_fold_out.csv", ["contrast", "protocol", "setting", "metric", "omitted_fold", "difference_pp", "seed0", "seed1", "seed2"], L)
Q = {(s[0], s[1], s[2], s[3]): s for s in S}; mk = list(K.values())[:5]; t = [r"\begin{tabular}{lllrrrrr}", r"\toprule", "Queries & Setting & Model & " + " & ".join(mk) + r" \\", r"\midrule"]
md = ["| Queries | Setting | Model | " + " | ".join(mk) + " | Gloss Hit@5 | Gloss Hit@10 |", "|---|---|---" + "|---:" * 7 + "|"]; lab = dict(zip(PR, ("All 7,549", "One per sign")))
for p in PR:
    for r in ("1+1", "4+1"):
        for m in M:
            v = [f"{Q[p, r, m, k][4]:.2f} ({Q[p, r, m, k][5]:.2f})" for k in K.values()]
            t.append(f"{lab[p]} & {r} & {m} & " + " & ".join(v[:5]) + r" \\"); md.append(f"| {lab[p]} | {r} | {m} | " + " | ".join(v) + " |")
open(f"{d}/table.tex", "w").write("\n".join(t + [r"\bottomrule", r"\end{tabular}"]) + "\n")
XF = {tuple(x[:4]): x for x in X if x[4] == "overall"}; XS = {}; XG = {}; XL = {}
for x in X:
    if x[4] == "seed": XS.setdefault(tuple(x[:4]), []).append(x[8])
    if x[4] == "signer": XG.setdefault(tuple(x[:4]), []).append(x[8])
for l in L: XL.setdefault(tuple(l[:4]), []).append(l[5])
md += ["", "| Queries | Setting | Metric | Contrast | Mean | Seeds 0 / 1 / 2 | Signers W/T/L | Signer range | Leave-one-fold-out range | Draws positive |", "|---|---|---|---|---:|---|---|---|---|---:|"]
for p in PR:
    for r in ("1+1", "4+1"):
        for k in ("Hit@1", "Hit@5", "Hit@10", "MRR", "mAP"):
            for x, y in PAIR:
                h = (f"{x} minus {y}", p, r, k); o = XF[h]
                md.append(f"| {lab[p]} | {r} | {k} | {x} − {y} | {o[8]:+.2f} | " + " / ".join(f"{v:+.2f}" for v in XS[h]) + f" | {o[9]}/{o[10]}/{o[11]} | {min(XG[h]):+.2f} to {max(XG[h]):+.2f} | {min(XL[h]):+.2f} to {max(XL[h]):+.2f} | {o[13]} |")
open(f"{d}/tables.md", "w").write("\n".join(md) + "\n")

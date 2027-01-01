"""Frozen-encoder retrieval protocols.

Populations (embedded once per model):
    asl_val   ASL-Citizen val     (checkpoint selection only)
    asl_test  ASL-Citizen test
    autsl     AUTSL, all splits
    slovo     Slovo, all splits, no_event dropped
    include   INCLUDE, all clips
    lsa64     LSA64 (Argentine), all clips
    wlpsl     WLPSL (Pakistani), all clips   } no signer IDs: -xs equals the
    ssl       SSL (Sri Lankan), all clips    } plain protocol (signer-uncontrolled)
    fdmse     FDMSE-ISL300 (Indian), front view, all clips (20 signers; evaluated separately)

Protocols on each population (suffix -xs = cross-signer: every gallery clip
from the query's signer is removed):
    whole, whole-xs   query = gallery = population, self excluded
    4+1, 4+1-xs       per class 4 random gallery clips + 1 query, 100 trials
    1+1, 1+1-xs       per class 1 gallery clip + 1 query, 100 trials
    native            AUTSL/Slovo test->train, INCLUDE signer-disjoint
                      query->gallery (S03, S09 held out)
    31w-4+1, 31w-1+1  as 4+1 / 1+1 but each trial uses 31 random classes
    (and -xs)         (the size of WLPSL), so chance is equal across
                      populations and they can be compared directly
    dict, dict-xs     dictionary-style (SignSeek): whole population, but
                      glosses are ranked by their best-matching clip
    dict-native       dictionary-style on the native split

Metrics: hit@1/5/10, mAP, MRR, R-precision, MAP@R (per query, averaged);
DCG for the dictionary protocols.

Trial samples depend only on labels and signers, never on a model; they are
generated once (fixed seed) and saved under cache/trials/, so all arms are
scored on identical trials and can be compared pairwise.

Standalone: python evaluate.py --run runs/<name> [--trials 100]
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CACHE, Bank, ClipDataset
from metrics import retrieve, retrieve_gloss, summarize

POPULATIONS = {
    "asl_val": ("asl", lambda m: m["split"] == "val"),
    "asl_test": ("asl", lambda m: m["split"] == "test"),
    "autsl": ("autsl", lambda m: True),
    "autsl_val": ("autsl", lambda m: m["split"] == "val"),  # checkpoint selection when AUTSL is the source (D19)
    "slovo": ("slovo", lambda m: m["label"] != "no_event"),
    "include": ("include", lambda m: True),
    "lsa64": ("lsa64", lambda m: True),
    "wlpsl": ("wlpsl", lambda m: True),
    "ssl": ("ssl", lambda m: True),
    "fdmse": ("fdmse", lambda m: True),  # FDMSE-ISL300 front view, all clips (not in the defaults)
}
DEFAULT_POPULATIONS = ("asl_test", "autsl", "slovo", "include", "lsa64", "wlpsl", "ssl")
NATIVE = {"autsl": ("test", "train"), "slovo": ("test", "train"), "include": ("query", "gallery")}
TRIAL_PROTOCOLS = {"4+1": (4, None), "1+1": (1, None), "31w-4+1": (4, 31), "31w-1+1": (1, 31)}
SUMMARY_KEYS = ("hit", "map", "mrr", "rprec", "dcg")


@torch.no_grad()
def embed(model, bank, indices, device, batch=512, workers=8):
    model.eval()
    loader = DataLoader(ClipDataset(bank, indices), batch_size=batch, num_workers=workers)
    return torch.cat([model(x.to(device, non_blocking=True), m.to(device, non_blocking=True))
                      for x, m, _ in loader])


class Population:
    """One population's clips, labels, signers and (once embedded) embeddings."""

    def __init__(self, bank, name):
        self.name = name
        keep = POPULATIONS[name][1]
        self.ids = [i for i, m in enumerate(bank.meta) if keep(m)]
        meta = [bank.meta[i] for i in self.ids]
        codes = {lab: k for k, lab in enumerate(sorted({m["label"] for m in meta}))}
        self.lab = np.array([codes[m["label"]] for m in meta])
        # unknown signers get a unique code so they never count as "same signer"
        sig = [m["signer"] if m["signer"] is not None else f"?{k}" for k, m in enumerate(meta)]
        scodes = {s: k for k, s in enumerate(sorted(set(sig)))}
        self.sig = np.array([scodes[s] for s in sig])
        self.split = np.array([m["split"] for m in meta])
        self.uids = [m["uid"] for m in meta]
        self.bank, self.emb = bank, None

    def embed(self, model, device):
        self.emb = embed(model, self.bank, self.ids, device)
        return self

    def run(self, model, q, g, cross_signer, gloss=False):
        """Retrieve for queries q from gallery g (positions into the population);
        gloss=True ranks glosses by their best clip (dictionary style)."""
        dev = self.emb.device
        q_t, g_t = torch.as_tensor(q, device=dev), torch.as_tensor(g, device=dev)
        sig = torch.as_tensor(self.sig, device=dev)

        def exclude(idx, device):
            qi = q_t[torch.as_tensor(idx, device=device)]
            drop = qi[:, None] == g_t[None, :]
            if cross_signer:
                drop |= sig[qi][:, None] == sig[g_t][None, :]
            return drop

        fn = retrieve_gloss if gloss else retrieve
        return fn(model.head.similarity, self.emb[q_t], self.emb[g_t], self.lab[q], self.lab[g], exclude)

    def trials(self, n_gallery, cross_signer, n_trials, seed=0, n_way=None):
        """Saved (query, gallery) samples. Per class and trial: one query and
        n_gallery gallery clips; with cross_signer the gallery clips of that
        class come from other signers (classes lacking them are skipped).
        With n_way, each trial first draws n_way classes among those that
        can supply such a sample (all of them if fewer)."""
        way = f"{n_way}w-" if n_way else ""
        tag = f"{self.name}_{way}{n_gallery}+1{'-xs' if cross_signer else ''}_n{n_trials}_seed{seed}"
        path = os.path.join(CACHE, "trials", tag + ".npz")
        if os.path.exists(path):
            z = np.load(path)
            return [(z[f"q{t}"], z[f"g{t}"]) for t in range(n_trials)]
        rng = np.random.default_rng(seed)
        by_class = {}
        for k, c in enumerate(self.lab):
            by_class.setdefault(c, []).append(k)
        out = []
        for _ in range(n_trials):
            drawn = []  # (query, gallery clips) per class that can supply them
            for c in sorted(by_class):
                members = np.array(by_class[c])
                if len(members) < n_gallery + 1:
                    continue
                q = rng.choice(members)
                pool = members[members != q]
                if cross_signer:
                    pool = pool[self.sig[pool] != self.sig[q]]
                    if len(pool) < n_gallery:
                        continue
                drawn.append((q, rng.choice(pool, n_gallery, replace=False)))
            if n_way and len(drawn) > n_way:
                drawn = [drawn[i] for i in sorted(rng.choice(len(drawn), n_way, replace=False))]
            qs = [q for q, _ in drawn]
            gs = [g for _, gal in drawn for g in gal]
            out.append((np.array(qs), np.array(sorted(gs))))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **{f"q{t}": q for t, (q, _) in enumerate(out)},
                 **{f"g{t}": g for t, (_, g) in enumerate(out)})
        return out


def protocols(pop):
    out = ["whole", "whole-xs"]
    if pop.name in NATIVE:
        out.append("native")
    for p in TRIAL_PROTOCOLS:
        out += [p, p + "-xs"]
    out += ["dict", "dict-xs"] + (["dict-native"] if pop.name in NATIVE else [])
    return out


def run_protocol(model, pop, protocol, n_trials):
    every = np.arange(len(pop.ids))
    xs = protocol.endswith("-xs")
    base = protocol.removesuffix("-xs")
    if base == "whole":
        return summarize(pop.run(model, every, every, xs)), None
    if base in ("native", "dict-native"):
        q_split, g_split = NATIVE[pop.name]
        q, g = np.flatnonzero(pop.split == q_split), np.flatnonzero(pop.split == g_split)
        return summarize(pop.run(model, q, g, False, gloss=base == "dict-native")), None
    if base == "dict":
        return summarize(pop.run(model, every, every, xs, gloss=True)), None
    n_gallery, n_way = TRIAL_PROTOCOLS[base]
    per_trial = [summarize(pop.run(model, q, g, xs))
                 for q, g in pop.trials(n_gallery, xs, n_trials, n_way=n_way)]
    keys = [k for k in per_trial[0] if k.startswith(SUMMARY_KEYS)]
    res = {k: float(np.mean([r[k] for r in per_trial])) for k in per_trial[0]}
    res.update({f"{k}_sd": float(np.std([r[k] for r in per_trial], ddof=1)) for k in keys})
    return res, {k: [r[k] for r in per_trial] for k in keys}


def evaluate(model, banks, device, populations=DEFAULT_POPULATIONS, only_protocols=None,
             n_trials=100, save_dir=None, save_emb=True):
    results, per_trial = {}, {}
    for name in populations:
        pop = Population(banks[POPULATIONS[name][0]], name).embed(model, device)
        results[name], per_trial[name] = {}, {}
        for p in protocols(pop):
            if only_protocols and p not in only_protocols:
                continue
            res, trials = run_protocol(model, pop, p, n_trials)
            results[name][p] = res
            if trials:
                per_trial[name][p] = trials
            sd = f" ±{res['hit@1_sd']:.2f}" if "hit@1_sd" in res else ""
            dcg = f" DCG {res['dcg']:.4f}" if "dcg" in res else ""
            print(f"  {name:9s} {p:11s} hit@1 {res['hit@1']:6.2f}{sd} hit@5 {res['hit@5']:6.2f} "
                  f"hit@10 {res['hit@10']:6.2f} mAP {res['map']:.4f} MRR {res['mrr']:.4f} "
                  f"RP {res['rprec']:.4f} MAP@R {res['map@r']:.4f}{dcg} (q={res['n_queries']})", flush=True)
        if save_dir and save_emb:
            os.makedirs(save_dir, exist_ok=True)
            np.save(os.path.join(save_dir, f"{name}_emb.npy"), pop.emb.cpu().numpy().astype(np.float32))
            json.dump({"uids": pop.uids, "labels": pop.lab.tolist(), "signers": pop.sig.tolist()},
                      open(os.path.join(save_dir, f"{name}_index.json"), "w"))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "per_trial.json")
        old = json.load(open(path)) if os.path.exists(path) else {}
        json.dump({**old, **per_trial}, open(path, "w"))
    return results


if __name__ == "__main__":
    from model import RetrievalModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--out", default="results_v2.json")
    ap.add_argument("--populations", nargs="+", default=list(DEFAULT_POPULATIONS))
    ap.add_argument("--eval-dir", default="eval_v2")
    ap.add_argument("--merge", action="store_true", help="add to an existing --out file")
    ap.add_argument("--protocols", nargs="+", default=None, help="only these protocols")
    a = ap.parse_args()
    ck = torch.load(os.path.join(a.run, a.ckpt), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"  # CPU fallback (release)
    import data as _data
    _data.T_OUT = cfg.get("frames", 64)  # clip length the model was trained with (time embeddings, resampling)
    proxies = ck["model"].get("head.proxies")
    model = RetrievalModel(cfg["arm"], alpha=cfg.get("alpha", 0.7), part_sep=cfg.get("part_sep", False),
                           late_joint_last=cfg.get("late_joint_last", False),
                           backbone=cfg.get("backbone", "transformer"), feat_drop=cfg.get("feat_drop", "none"), init_c=cfg["init_c"],
                           margin=cfg.get("margin", 0.0), loss=cfg.get("loss", "supcon"),
                           n_classes=(proxies.shape[0] if proxies is not None else ck["model"]["head.classifier.weight"].shape[0]
                                  if "head.classifier.weight" in ck["model"] else 0),
                           dim=cfg.get("dim", 128), clip_r=cfg.get("clip_r", 2.3)).to(dev)
    model.load_state_dict(ck["model"])
    banks = {n: Bank(n) for n in {POPULATIONS[p][0] for p in a.populations}}
    res = evaluate(model, banks, dev, a.populations, a.protocols, n_trials=a.trials,
                   save_dir=os.path.join(a.run, a.eval_dir))
    res["best_epoch"] = ck["epoch"]
    out = os.path.join(a.run, a.out)
    if a.merge and os.path.exists(out):  # merge per population, keeping other protocols
        old = json.load(open(out))
        res = {**old, **{k: {**old.get(k, {}), **v} if isinstance(v, dict) else v for k, v in res.items()}}
    json.dump(res, open(out, "w"), indent=1)

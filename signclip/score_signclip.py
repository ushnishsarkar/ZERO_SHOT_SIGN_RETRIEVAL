"""D15: score SignCLIP embeddings (signclip/embed_signclip.py) with our own protocols, on the saved trials.

    python signclip/score_signclip.py --seed 0   ->  runs/SignCLIP_noface_s{seed}/results.json

Cosine similarity (embeddings L2-normalised); every protocol of evaluate.py on asl_test and the six targets (and
fdmse into results_fdmse.json), exactly as evaluate.evaluate does for our encoders, with a stand-in model whose
head.similarity is cosine. Embedding rows are matched to population clips by uid (asserted).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from data import Bank  # noqa: E402
from evaluate import DEFAULT_POPULATIONS, POPULATIONS, Population, protocols, run_protocol  # noqa: E402


class Cosine:
    class head:
        @staticmethod
        def similarity(q, g):
            return q @ g.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    run = os.path.join(ROOT, "runs", f"SignCLIP_noface_s{a.seed}")
    banks = {}
    for out_name, pops in (("results.json", DEFAULT_POPULATIONS), ("results_fdmse.json", ("fdmse",))):
        results = {}
        for name in pops:
            ds = POPULATIONS[name][0]
            bank = banks.setdefault(ds, Bank(ds))
            pop = Population(bank, name)
            E = np.load(os.path.join(run, "emb", f"{ds}_emb.npy"))
            uids = json.load(open(os.path.join(run, "emb", f"{ds}_uids.json")))
            assert uids == [m["uid"] for m in bank.meta], ds
            e = torch.as_tensor(E[pop.ids], device="cuda")
            pop.emb = e / e.norm(dim=1, keepdim=True)
            results[name] = {}
            for p in protocols(pop):
                res, _ = run_protocol(Cosine, pop, p, 100)
                results[name][p] = res
            print(name, {p: round(results[name][p]["hit@1"], 2) for p in ("whole-xs", "1+1-xs")}, flush=True)
        json.dump(results, open(os.path.join(run, out_name), "w"), indent=1)


if __name__ == "__main__":
    main()

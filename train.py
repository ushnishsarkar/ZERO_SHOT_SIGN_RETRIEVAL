"""Train one arm on ASL-Citizen train, select on ASL-Citizen val, then
evaluate the frozen model on every protocol.

python train.py --arm H-P --seed 0 [--epochs 40] [--resume]
Outputs runs/<arm>_s<seed>/: config.json, code/, history.jsonl, log.txt,
last.pt (every epoch, resumable), best.pt, results.json, eval/.
"""
import argparse
import glob
import json
import math
import os
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import data
from data import Bank, ClipDataset, PKSampler
from evaluate import DEFAULT_POPULATIONS, POPULATIONS, Population, evaluate, run_protocol
from model import ARMS, RetrievalModel
from occlusion import PART_IDX, Occluded

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=300, help="optimizer steps per epoch")
    ap.add_argument("--P", type=int, default=32, help="classes per batch")
    ap.add_argument("--K", type=int, default=4, help="clips per class")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--unif", type=float, default=0.0, help="weight of directional uniformity")
    ap.add_argument("--margin", type=float, default=0.0, help="Geo-Sign learnable negative margin init (0=off)")
    ap.add_argument("--alpha", type=float, default=0.7, help="G-R: weight of the main loss")
    ap.add_argument("--loss", default="supcon", choices=["supcon", "infonce", "proxynca", "ce"])
    ap.add_argument("--dim", type=int, default=128, help="embedding dimension per slot")
    ap.add_argument("--frames", type=int, default=64, help="clip length after resampling (frames); clip-length ablation")
    ap.add_argument("--proxy_lr_mult", type=float, default=10.0, help="proxynca: proxy lr multiplier")
    ap.add_argument("--init_c", type=float, default=1.0)
    ap.add_argument("--init_tau", type=float, default=0.1, help="initial temperature (tau is learned)")
    ap.add_argument("--part_sep", action="store_true", help="D6: no attention across body/hand parts")
    ap.add_argument("--hand_link", action="store_true", help="D24: with --part_sep, the two hands may attend to each other")
    ap.add_argument("--late_joint_last", action="store_true",
                    help="D44: with --part_sep, the last Transformer layer attends across parts over observed tokens (W W W J)")
    ap.add_argument("--clip_r", type=float, default=2.3, help="D16: tangent norm bound sqrt(c)|v| <= clip_r")
    ap.add_argument("--fix_c", action="store_true", help="D11: hyperbolic curvature fixed at --init_c (not learned)")
    ap.add_argument("--drop", default="none", choices=["none", "hands", "body"],
                    help="D13: remove these parts in training AND evaluation (retrained part models)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--trials", type=int, default=100, help="random 4+1 / 1+1 trials in final eval")
    ap.add_argument("--source", default="asl", choices=["asl", "autsl"],
                    help="D19: training corpus (train split; checkpoint selection on its val split)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing")
    a = ap.parse_args()
    if a.hand_link:
        assert a.part_sep, "--hand_link needs --part_sep"
        a.part_sep = "hands"  # stored in config.json, so every loader builds the same mask
    if a.late_joint_last:
        assert a.part_sep is True, "--late_joint_last needs --part_sep (and not --hand_link)"
    return a


def param_groups(model, wd, lr, proxy_lr_mult):
    decay, no_decay, proxies = [], [], []
    for n, p in model.named_parameters():
        if n.endswith("proxies"):
            proxies.append(p)
        else:
            (decay if p.ndim >= 2 and "_emb" not in n and "absent" not in n else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]
    if proxies:
        groups.append({"params": proxies, "weight_decay": 0.0, "lr": lr * proxy_lr_mult})
    return groups


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return f


def head_scalars(head):
    out = {"tau": head.tau.item()}
    if head.margin is not None:
        out["margin"] = head.margin.item()
    if hasattr(head, "c_raw"):
        out["c"] = head.c.item()
    if hasattr(head, "log_scale"):
        out["scale"] = head.log_scale.exp().tolist()
    return out


def main():
    a = parse()
    if a.smoke:
        a.epochs, a.steps, a.warmup, a.trials = 2, 20, 10, 2
    tag = (f"{a.arm}_u{a.unif:g}" + (f"_m{a.margin:g}" if a.margin else "")
           + (f"_L{a.loss}" if a.loss != "supcon" else "") + (f"_D{a.dim}" if a.dim != 128 else "")
           + (f"_T{a.init_tau:g}" if a.init_tau != 0.1 else "") + (f"_F{a.frames}" if a.frames != 64 else "")
           + ("_XH" if a.part_sep == "hands" else "_X" if a.part_sep else "") + ("_LF4" if a.late_joint_last else "")
           + (f"_C{a.init_c:g}" if a.fix_c else "")
           + (f"_R{a.clip_r:g}" if a.clip_r != 2.3 else "") + (f"_K{a.K}" if a.K != 4 else "") + (f"_NO{a.drop}" if a.drop != "none" else "")
           + (f"_SRC{a.source}" if a.source != "asl" else "") + f"_s{a.seed}")
    tag += "_smoke" if a.smoke else ""
    run = a.out or os.path.join(HERE, "runs", tag)
    os.makedirs(run, exist_ok=True)
    log = open(os.path.join(run, "log.txt"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    data.T_OUT = a.frames  # resampling length for the dataset, the evaluation and the time embeddings
    device = "cuda"
    banks = {n: Bank(n) for n in {POPULATIONS[p][0] for p in DEFAULT_POPULATIONS}}
    src = banks[a.source]  # the training corpus: ASL-Citizen by default, AUTSL for the source swap (D19)
    train_idx = src.select("train")
    labels = [src.meta[i]["label"] for i in train_idx]
    signers = [src.meta[i]["signer"] for i in train_idx]
    lab_codes = {lab: k for k, lab in enumerate(sorted(set(labels)))}
    lab_t = torch.tensor([lab_codes[x] for x in labels])

    val_pop = Population(src, f"{a.source}_val")
    dataset = ClipDataset(src, train_idx, train=True, seed=a.seed)
    sampler = PKSampler(labels, signers, a.P, a.K, a.steps, seed=a.seed)
    model = RetrievalModel(a.arm, alpha=a.alpha, part_sep=a.part_sep, init_c=a.init_c, margin=a.margin,
                           loss=a.loss, n_classes=len(lab_codes), dim=a.dim, init_tau=a.init_tau, clip_r=a.clip_r,
                           late_joint_last=a.late_joint_last).to(device)
    if a.fix_c:
        assert hasattr(model.head, "c_raw") and model.aux is None, "--fix_c needs a hyperbolic arm without aux head"
        model.head.c_raw.requires_grad_(False)
    dropped = {"none": [], "hands": ["left", "right"], "body": ["body"]}[a.drop]
    # evaluation sees the same inputs as training (parts removed exactly as occlusion.py does at test time)
    emodel = Occluded(model, dropped) if dropped else model
    opt = torch.optim.AdamW(param_groups(model, a.wd, a.lr, a.proxy_lr_mult), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup, a.epochs * a.steps))

    start, best, history = 0, -1.0, []
    if a.resume and os.path.exists(os.path.join(run, "last.pt")):
        ck = torch.load(os.path.join(run, "last.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["torch_rng"])
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        say(f"resumed at epoch {start}, best val hit@1 {best:.2f}")
    else:
        code_dir = os.path.join(run, "code")
        os.makedirs(code_dir, exist_ok=True)
        for f in glob.glob(os.path.join(HERE, "*.py")):
            shutil.copy(f, code_dir)
        json.dump(vars(a), open(os.path.join(run, "config.json"), "w"), indent=1)
        n_params = sum(p.numel() for p in model.parameters())
        say(f"arm {a.arm} seed {a.seed}: {len(train_idx)} train clips, {len(lab_codes)} glosses, "
            f"{n_params / 1e6:.2f}M params")

    for epoch in range(start, a.epochs):
        model.train()
        dataset.epoch = epoch
        sampler.set_epoch(epoch)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=a.workers, pin_memory=True)
        t0, losses, stats = time.time(), [], []
        for x, m, k in loader:
            x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
            y = lab_t[k].to(device)
            for p in dropped:
                x[:, :, data.PARTS[p]] = 0
                m[:, :, PART_IDX[p]] = False
            loss = model.loss(model(x, m), y, a.unif)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            st = {k: v.float().cpu().numpy() for k, v in getattr(model.head, "stats", {}).items()}
            if model.aux is not None:
                st.update({"aux_" + k: v.float().cpu().numpy() for k, v in model.aux.stats.items()})
            stats.append(st)

        val, _ = run_protocol(emodel, val_pop.embed(emodel, device), "whole-xs", 0)
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "val_hit@1": val["hit@1"],
               "val_hit@5": val["hit@5"], "val_map": val["map"], "lr": sched.get_last_lr()[0],
               "sec": time.time() - t0, **head_scalars(model.head)}
        for key in (stats[0] if stats and stats[0] else {}):
            rec[key] = np.mean([s[key] for s in stats], 0).round(4).tolist()
        history.append(rec)
        with open(os.path.join(run, "history.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        improved = val["hit@1"] > best
        if improved:
            best = val["hit@1"]
        say(f"ep {epoch:3d} loss {rec['loss']:.4f} val hit@1 {val['hit@1']:.2f} hit@5 {val['hit@5']:.2f} "
            f"mAP {val['map']:.4f} {head_scalars(model.head)} "
            + " ".join(f"{k}={rec[k]}" for k in ("radius", "clipped", "weights", "attn_entropy", "rel_norm", "aux_radius", "aux_weights") if k in rec)
            + f" ({rec['sec']:.0f}s){' *' if improved else ''}")
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "torch_rng": torch.get_rng_state(), "epoch": epoch, "best": best, "history": history,
              "config": vars(a)}
        torch.save(ck, os.path.join(run, "last.pt.tmp"))
        os.replace(os.path.join(run, "last.pt.tmp"), os.path.join(run, "last.pt"))
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val, "config": vars(a)},
                       os.path.join(run, "best.pt"))

    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    say(f"final evaluation with best epoch {ck['epoch']} (val hit@1 {ck['val']['hit@1']:.2f})")
    res = evaluate(emodel, banks, device, n_trials=a.trials, save_dir=os.path.join(run, "eval"))
    res["best_epoch"] = ck["epoch"]
    res["head"] = head_scalars(model.head)
    json.dump(res, open(os.path.join(run, "results.json"), "w"), indent=1)
    say("done")


if __name__ == "__main__":
    main()

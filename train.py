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
    ap.add_argument("--backbone", default="transformer", choices=["transformer", "stgcn", "slgcn"],
                    help="D40: ST-GCN encoder trained from scratch on the same input (same head and loss)")
    ap.add_argument("--feat_drop", default="none", choices=["none", "rel", "vel", "valid"],
                    help="D40: zero this feature group of Eq. (1) in training and evaluation")
    ap.add_argument("--no_aug", default="none", choices=["none", "temporal", "spatial", "all"],
                    help="D40: switch off this training augmentation")
    ap.add_argument("--log_extra", action="store_true",
                    help="D42: per epoch, log a hash of the sampled clip indices, batch sizes, val Hit@10, "
                         "train/val/checkpoint seconds and peak GPU memory (no effect on training)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--trials", type=int, default=100, help="random 4+1 / 1+1 trials in final eval")
    ap.add_argument("--source", default="asl", choices=["asl", "autsl"],
                    help="D19: training corpus (train split; checkpoint selection on its val split)")
    ap.add_argument("--n_signs", type=int, default=0, help="D30: train on this many randomly drawn signs (0 = all)")
    ap.add_argument("--max_per_sign", type=int, default=0, help="D30: keep at most this many clips per sign (0 = all)")
    ap.add_argument("--train_splits", default="train",
                    help="D31: comma-separated splits of the source used for training (validation split never)")
    ap.add_argument("--subset_seed", type=int, default=0, help="D30: seed of the sign/clip draw (fixed across --seed)")
    ap.add_argument("--init_from", default=None, help="D32: continue from RUN/last.pt (weights, AdamW state, best) with a new schedule")
    ap.add_argument("--es_patience", type=int, default=0, help="D32: stop after N epochs without val gain > --es_delta (0 = off)")
    ap.add_argument("--es_delta", type=float, default=0.0, help="D32: minimum val hit@1 gain (points) that resets early stopping")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing")
    a = ap.parse_args()
    if a.hand_link:
        assert a.part_sep, "--hand_link needs --part_sep"
        a.part_sep = "hands"  # stored in config.json, so every loader builds the same mask
    if a.late_joint_last:  # D44: a separate Boolean in config.json, never a new part_sep value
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
           + (f"_SRC{a.source}" if a.source != "asl" else "")
           + (f"_V{a.n_signs}" if a.n_signs else "") + (f"_M{a.max_per_sign}" if a.max_per_sign else "") + ("_TR" + a.train_splits.replace(",", "+") if a.train_splits != "train" else "")
           + ("_CONT" if a.init_from else "") + (f"_ES{a.es_patience}" if a.es_patience else "")
           + (f"_P{a.P}" if a.P != 32 else "") + ("_BBstgcn" if a.backbone == "stgcn" else "_BBslgcn" if a.backbone == "slgcn" else "")
           + (f"_FD{a.feat_drop}" if a.feat_drop != "none" else "") + (f"_NA{a.no_aug}" if a.no_aug != "none" else "")
           + f"_s{a.seed}")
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
    splits = a.train_splits.split(",")
    assert "val" not in splits and len(set(splits)) == len(splits), splits
    train_idx = sorted(i for sp in splits for i in src.select(sp))
    if a.n_signs or a.max_per_sign:  # D30: random subset of the training split, same draw for every training seed
        rs = np.random.RandomState(a.subset_seed)
        by = {}
        for i in train_idx:
            by.setdefault(src.meta[i]["label"], []).append(i)
        keep = sorted(by)
        if a.n_signs:
            keep = sorted(rs.choice(keep, a.n_signs, replace=False).tolist())
        train_idx = sorted(j for lab in keep for j in (
            sorted(rs.choice(by[lab], a.max_per_sign, replace=False).tolist())
            if a.max_per_sign and len(by[lab]) > a.max_per_sign else by[lab]))
    labels = [src.meta[i]["label"] for i in train_idx]
    signers = [src.meta[i]["signer"] for i in train_idx]
    lab_codes = {lab: k for k, lab in enumerate(sorted(set(labels)))}
    lab_t = torch.tensor([lab_codes[x] for x in labels])

    val_pop = Population(src, f"{a.source}_val")
    dataset = ClipDataset(src, train_idx, train=True, seed=a.seed, temporal_aug=a.no_aug not in ("temporal", "all"),
                          spatial_aug=a.no_aug not in ("spatial", "all"))
    sampler = PKSampler(labels, signers, a.P, a.K, a.steps, seed=a.seed)
    model = RetrievalModel(a.arm, alpha=a.alpha, part_sep=a.part_sep, init_c=a.init_c, margin=a.margin,
                           loss=a.loss, n_classes=len(lab_codes), dim=a.dim, init_tau=a.init_tau, clip_r=a.clip_r,
                           backbone=a.backbone, feat_drop=a.feat_drop, late_joint_last=a.late_joint_last).to(device)
    if a.fix_c:
        assert hasattr(model.head, "c_raw") and model.aux is None, "--fix_c needs a hyperbolic arm without aux head"
        model.head.c_raw.requires_grad_(False)
    dropped = {"none": [], "hands": ["left", "right"], "body": ["body"]}[a.drop]
    # evaluation sees the same inputs as training (parts removed exactly as occlusion.py does at test time)
    emodel = Occluded(model, dropped) if dropped else model
    opt = torch.optim.AdamW(param_groups(model, a.wd, a.lr, a.proxy_lr_mult), lr=a.lr)
    cont, src_ck = 0, None
    if a.init_from:  # D32: the new schedule spans only the extra epochs
        src_ck = torch.load(os.path.join(a.init_from, "last.pt"), map_location="cpu", weights_only=False)
        cont = src_ck["epoch"] + 1
        assert a.epochs > cont, (a.epochs, cont)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.warmup, (a.epochs - cont) * a.steps))

    start, best, history = 0, -1.0, []
    es_best, es_wait = -1.0, 0
    if a.resume and os.path.exists(os.path.join(run, "last.pt")):
        ck = torch.load(os.path.join(run, "last.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["torch_rng"])
        start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        es_best, es_wait = ck.get("es", (best, 0))
        say(f"resumed at epoch {start}, best val hit@1 {best:.2f}")
    elif a.init_from:  # D32
        base = [g["lr"] for g in opt.param_groups]
        model.load_state_dict(src_ck["model"])
        opt.load_state_dict(src_ck["opt"])  # keeps the AdamW moments; learning rates come from the new schedule
        for g, lr in zip(opt.param_groups, base, strict=True):
            g["initial_lr"], g["lr"] = lr, lr * sched.lr_lambdas[0](0)
        torch.set_rng_state(src_ck["torch_rng"])
        start, best, history = cont, src_ck["best"], list(src_ck["history"])
        es_best = best
        shutil.copy(os.path.join(a.init_from, "best.pt"), os.path.join(run, "best.pt"))
        shutil.copytree(os.path.join(a.init_from, "code"), os.path.join(run, "code_source"), dirs_exist_ok=True)
        os.makedirs(os.path.join(run, "code"), exist_ok=True)
        for f in glob.glob(os.path.join(HERE, "*.py")):
            shutil.copy(f, os.path.join(run, "code"))
        json.dump(vars(a), open(os.path.join(run, "config.json"), "w"), indent=1)
        with open(os.path.join(run, "history.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in history)
        say(f"continued from {a.init_from} after epoch {cont - 1} (best val hit@1 {best:.2f}): "
            f"{len(train_idx)} train clips, epochs {cont}-{a.epochs - 1}, peak lr {a.lr:g}, warm-up {a.warmup} steps, "
            f"early stopping patience {a.es_patience} delta {a.es_delta:g}")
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
        if a.es_patience and es_wait >= a.es_patience:
            break
        model.train()
        dataset.epoch = epoch
        sampler.set_epoch(epoch)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=a.workers, pin_memory=True)
        t0, losses, stats = time.time(), [], []
        if a.log_extra:  # D42
            import hashlib
            bhash, bsizes = hashlib.sha256(), []
            torch.cuda.reset_peak_memory_stats()
        for x, m, k in loader:
            if a.log_extra:
                bhash.update(k.numpy().astype("<i8").tobytes())
                bsizes.append(len(k))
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

        t_train = time.time() - t0
        sched_train = getattr(model.encoder, "executed", None)  # D44: schedule run by the last training forward
        val, _ = run_protocol(emodel, val_pop.embed(emodel, device), "whole-xs", 0)
        rec = {"epoch": epoch, "loss": float(np.mean(losses)), "val_hit@1": val["hit@1"],
               "val_hit@5": val["hit@5"], "val_map": val["map"], "lr": sched.get_last_lr()[0],
               "sec": time.time() - t0, **head_scalars(model.head)}
        if a.log_extra:  # D42
            rec.update(val_hit10=val["hit@10"], train_sec=t_train, val_sec=rec["sec"] - t_train, n_batches=len(bsizes),
                       batch_size_min=min(bsizes), batch_size_max=max(bsizes), batch_size_mean=float(np.mean(bsizes)),
                       batch_sha256=bhash.hexdigest(), peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                       executed_schedule_train=sched_train, executed_schedule_val=getattr(model.encoder, "executed", None))
        for key in (stats[0] if stats and stats[0] else {}):
            rec[key] = np.mean([s[key] for s in stats], 0).round(4).tolist()
        history.append(rec)
        with open(os.path.join(run, "history.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        improved = val["hit@1"] > best
        if improved:
            best = val["hit@1"]
        if val["hit@1"] > es_best + a.es_delta:  # D32 early stopping (counter unused unless --es_patience)
            es_best, es_wait = val["hit@1"], 0
        else:
            es_wait += 1
        say(f"ep {epoch:3d} loss {rec['loss']:.4f} val hit@1 {val['hit@1']:.2f} hit@5 {val['hit@5']:.2f} "
            f"mAP {val['map']:.4f} {head_scalars(model.head)} "
            + " ".join(f"{k}={rec[k]}" for k in ("radius", "clipped", "weights", "attn_entropy", "rel_norm", "aux_radius", "aux_weights") if k in rec)
            + f" ({rec['sec']:.0f}s){' *' if improved else ''}"
            + (f" es {es_wait}/{a.es_patience}" if a.es_patience else ""))
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "torch_rng": torch.get_rng_state(), "epoch": epoch, "best": best, "history": history,
              "config": vars(a), "es": (es_best, es_wait)}
        t_ck = time.time()
        torch.save(ck, os.path.join(run, "last.pt.tmp"))
        os.replace(os.path.join(run, "last.pt.tmp"), os.path.join(run, "last.pt"))
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val, "config": vars(a)},
                       os.path.join(run, "best.pt"))
        if a.log_extra:  # D42: checkpoint-writing time per epoch
            with open(os.path.join(run, "timing.jsonl"), "a") as f:
                f.write(json.dumps({"epoch": epoch, "ckpt_sec": time.time() - t_ck}) + "\n")

    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    say(f"final evaluation with best epoch {ck['epoch']} (val hit@1 {ck['val']['hit@1']:.2f})")
    t_eval = time.time()
    res = evaluate(emodel, banks, device, n_trials=a.trials, save_dir=os.path.join(run, "eval"))
    if a.log_extra:  # D42
        res["eval_sec"] = time.time() - t_eval
        res["executed_schedule_eval"] = getattr(model.encoder, "executed", None)  # D44
    res["best_epoch"] = ck["epoch"]
    res["last_epoch"] = history[-1]["epoch"]
    if a.es_patience and es_wait >= a.es_patience:
        say(f"early stop after epoch {history[-1]['epoch']}")
    res["head"] = head_scalars(model.head)
    json.dump(res, open(os.path.join(run, "results.json"), "w"), indent=1)
    say("done")


if __name__ == "__main__":
    main()

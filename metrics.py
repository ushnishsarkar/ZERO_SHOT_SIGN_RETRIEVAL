"""Contrastive losses and query/gallery retrieval metrics."""
import math

import numpy as np
import torch

KS = (1, 5, 10)


def supcon_loss(logits, labels):
    """Supervised contrastive loss (all same-label clips are positives).
    logits [B, B] = similarity / tau; self pairs are excluded."""
    B = logits.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=logits.device)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    logits = logits.masked_fill(eye, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    has = n_pos > 0
    per_anchor = -(log_prob.masked_fill(~pos, 0).sum(1)[has] / n_pos[has])
    return per_anchor.mean() if has.any() else logits.sum() * 0


def infonce_loss(logits, labels):
    """InfoNCE over (anchor, positive) pairs: each positive competes only
    with the anchor's negatives, -log e^l_ip / (e^l_ip + sum_neg e^l_in).
    Unlike SupCon, the anchor's other positives are not in the denominator.
    logits [B, B] = similarity / tau; self pairs are excluded."""
    B = logits.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=logits.device)
    same = labels[:, None] == labels[None, :]
    pos = same & ~eye
    neg_lse = torch.logsumexp(logits.masked_fill(same, float("-inf")), dim=1, keepdim=True)
    pair = torch.logaddexp(logits, neg_lse) - logits
    n_pos = pos.sum(1)
    has = n_pos > 0
    per_anchor = pair.masked_fill(~pos, 0).sum(1)[has] / n_pos[has]
    return per_anchor.mean() if has.any() else logits.sum() * 0


def uniformity_loss(z, t=2.0):
    """Off-diagonal uniformity (Wang & Isola, 2020) on feature directions.
    z [B, P, D]: applied per part slot on z/|z| and averaged, so every
    geometry gets the identical regulariser."""
    u = torch.nn.functional.normalize(z, dim=-1).transpose(0, 1)  # [P, B, D]
    sq = (2 - 2 * u @ u.transpose(1, 2)).clamp_min(0)
    B = u.shape[1]
    off = ~torch.eye(B, dtype=torch.bool, device=z.device)
    return torch.stack([torch.logsumexp(-t * s[off], 0) - math.log(B * (B - 1)) for s in sq]).mean()


@torch.no_grad()
def retrieve(sim_fn, q_emb, g_emb, q_lab, g_lab, exclude=None, chunk=512, ks=KS):
    """Rank the gallery for every query.

    sim_fn(q, g) -> [n, M] similarities. q_lab/g_lab are integer arrays.
    exclude(q_idx [n], device) -> bool [n, M] of gallery items to drop for
    those queries (self matches, same signer), or None.
    Returns per-query arrays: hit@k for each k, AP, reciprocal rank of the
    first positive (rr), R-precision and MAP@R (Musgrave et al., 2020; R =
    number of positives in the gallery), and a validity mask (queries with
    no positive left in the gallery are invalid).
    """
    dev = g_emb.device
    g_lab_t = torch.as_tensor(g_lab, device=dev)
    hits = {k: [] for k in ks}
    aps, rrs, rprecs, mapr, valid = [], [], [], [], []
    for s in range(0, len(q_emb), chunk):
        idx = np.arange(s, min(s + chunk, len(q_emb)))
        sim = sim_fn(q_emb[idx].to(dev), g_emb).double()
        pos = g_lab_t[None, :] == torch.as_tensor(q_lab[idx], device=dev)[:, None]
        if exclude is not None:
            drop = exclude(idx, dev)
            sim = sim.masked_fill(drop, float("-inf"))
            pos = pos & ~drop
        order = sim.argsort(dim=1, descending=True)
        ranked_pos = pos.gather(1, order)
        n_pos = ranked_pos.sum(1)
        for k in ks:
            hits[k].append(ranked_pos[:, :k].any(1).cpu())
        cum = ranked_pos.cumsum(1)
        ranks = torch.arange(1, ranked_pos.shape[1] + 1, device=dev)
        prec = cum / ranks
        ap = (prec * ranked_pos).sum(1) / n_pos.clamp_min(1)
        aps.append(ap.cpu())
        first = ranked_pos.to(torch.int8).argmax(1)
        rrs.append(torch.where(n_pos > 0, 1.0 / (first + 1).double(), 0.0).cpu())
        R = n_pos.clamp_min(1)
        in_r = ranks[None, :] <= R[:, None]
        rprecs.append((cum.gather(1, (R - 1)[:, None]).squeeze(1) / R).cpu())
        mapr.append(((prec * ranked_pos * in_r).sum(1) / R).cpu())
        valid.append((n_pos > 0).cpu())
    out = {f"hit@{k}": torch.cat(v).numpy() for k, v in hits.items()}
    out["ap"] = torch.cat(aps).numpy()
    out["rr"] = torch.cat(rrs).numpy()
    out["rprec"] = torch.cat(rprecs).numpy()
    out["map@r"] = torch.cat(mapr).numpy()
    out["valid"] = torch.cat(valid).numpy()
    return out


@torch.no_grad()
def retrieve_gloss(sim_fn, q_emb, g_emb, q_lab, g_lab, exclude=None, chunk=512, ks=KS):
    """Dictionary-style retrieval (as in SignSeek, Asasi et al., 2026): each
    gloss is scored by its best-matching gallery clip and glosses are ranked,
    so every query has exactly one relevant item (its gloss). Glosses with no
    gallery clip left after exclusion are not ranked. Returns the same
    per-query arrays as retrieve() plus DCG = 1 / log2(1 + rank)."""
    dev = g_emb.device
    classes, g_cls = np.unique(g_lab, return_inverse=True)
    g_cls_t = torch.as_tensor(g_cls, device=dev)
    q_cls = np.searchsorted(classes, q_lab)
    q_in = (q_cls < len(classes)) & (classes[np.minimum(q_cls, len(classes) - 1)] == q_lab)
    out = {k: [] for k in ["rank", "valid"]}
    for s in range(0, len(q_emb), chunk):
        idx = np.arange(s, min(s + chunk, len(q_emb)))
        sim = sim_fn(q_emb[idx].to(dev), g_emb).double()
        if exclude is not None:
            sim = sim.masked_fill(exclude(idx, dev), float("-inf"))
        score = torch.full((len(idx), len(classes)), float("-inf"), device=dev, dtype=sim.dtype)
        score = score.scatter_reduce(1, g_cls_t[None].expand(len(idx), -1), sim, "amax")
        target = torch.as_tensor(np.minimum(q_cls[idx], len(classes) - 1), device=dev)
        t_score = score.gather(1, target[:, None])
        rank = 1 + (score > t_score).sum(1)
        valid = torch.as_tensor(q_in[idx], device=dev) & torch.isfinite(t_score.squeeze(1))
        out["rank"].append(rank.cpu())
        out["valid"].append(valid.cpu())
    rank = torch.cat(out["rank"]).double().numpy()
    res = {f"hit@{k}": rank <= k for k in ks}
    res.update(ap=1 / rank, rr=1 / rank, rprec=(rank == 1).astype(float), **{"map@r": (rank == 1).astype(float)},
               dcg=1 / np.log2(1 + rank), valid=torch.cat(out["valid"]).numpy())
    return res


def summarize(per_query):
    v = per_query["valid"]
    res = {k: float(per_query[k][v].mean() * 100 if k.startswith("hit") else per_query[k][v].mean())
           for k in per_query if k != "valid"}
    res["map"] = res.pop("ap")
    res["mrr"] = res.pop("rr")
    res["n_queries"] = int(v.sum())
    res["n_dropped"] = int((~v).sum())
    return res

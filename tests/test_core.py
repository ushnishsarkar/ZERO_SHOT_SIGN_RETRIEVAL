import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), ".experiment_deps"))

import geometry as geo  # noqa: E402
from data import FLIP_PERM, augment, features  # noqa: E402
from metrics import infonce_loss, retrieve, retrieve_gloss, summarize, supcon_loss, uniformity_loss  # noqa: E402
from model import ARMS, RetrievalModel  # noqa: E402

torch.manual_seed(0)
C = torch.tensor(1.3, dtype=torch.float64)


def rand_ball(n, d=8, r=0.7):
    v = torch.randn(n, d, dtype=torch.float64)
    return v / v.norm(dim=-1, keepdim=True) * torch.rand(n, 1, dtype=torch.float64) * r / C.sqrt()


def test_exp_log_inverse():
    v = torch.randn(10, 8, dtype=torch.float64)
    assert torch.allclose(geo.logmap0(geo.expmap0(v, C), C), v, atol=1e-8)
    x, y = rand_ball(10), rand_ball(10)
    assert torch.allclose(geo.expmap(x, geo.logmap(x, y, C), C), y, atol=1e-8)


def test_distances_agree_with_geoopt():
    geoopt = pytest.importorskip("geoopt")
    ball = geoopt.PoincareBall(c=C.item())
    x, y = rand_ball(6), rand_ball(7)
    ref = ball.dist(x[:, None], y[None])
    assert torch.allclose(geo.dist(x[:, None], y[None], C), ref, atol=1e-7)
    assert torch.allclose(geo.pairwise_dist(x, y, C), ref, atol=1e-6)
    assert torch.allclose(geo.dist0(x, C), ball.dist0(x), atol=1e-8)


def test_frechet_mean_is_stationary():
    x = rand_ball(3)[None]
    w = torch.softmax(torch.randn(1, 3, dtype=torch.float64), -1)
    mu = geo.frechet_mean(x, w, C, iters=30)
    grad = (w[..., None] * geo.logmap(mu[:, None], x, C)).sum(1)
    assert grad.norm() < 1e-8
    # nearby points never have a lower weighted sum of squared distances
    f = lambda m: (w * geo.dist(m[:, None], x, C).pow(2)).sum()
    for _ in range(20):
        assert f(mu) <= f(geo.project(mu + 1e-3 * torch.randn_like(mu), C)) + 1e-12


def test_supcon_matches_loop():
    logits = torch.randn(6, 6, dtype=torch.float64)
    y = torch.tensor([0, 0, 1, 1, 1, 2])
    ref = []
    for i in range(6):
        others = [j for j in range(6) if j != i]
        lse = torch.logsumexp(logits[i, others], 0)
        pos = [j for j in others if y[j] == y[i]]
        if pos:
            ref.append(-torch.stack([logits[i, j] - lse for j in pos]).mean())
    assert torch.allclose(supcon_loss(logits, y), torch.stack(ref).mean())


def test_uniformity_value():
    z = torch.eye(4, dtype=torch.float64)[:, None]  # orthogonal: squared distance 2
    assert torch.allclose(uniformity_loss(z), torch.tensor(-4.0, dtype=torch.float64))


def test_retrieval_metrics():
    q = torch.tensor([[1.0, 0.0]])
    g = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.5, 0.5]])
    sim = lambda a, b: a @ b.T
    out = retrieve(sim, q, g, np.array([1]), np.array([0, 1, 1, 0]))
    # ranking: g0 (neg), g1 (pos), g3 (neg), g2 (pos) -> AP = (1/2 + 2/4) / 2
    assert out["hit@1"][0] == 0 and out["hit@5"][0] == 1
    assert np.isclose(out["ap"][0], 0.5)
    assert np.isclose(out["rr"][0], 0.5)          # first positive at rank 2
    assert np.isclose(out["rprec"][0], 0.5)       # R=2: one positive in the top 2
    assert np.isclose(out["map@r"][0], 0.25)      # (P@2 = 1/2) / R
    drop = lambda idx, dev: torch.tensor([[False, True, False, False]])
    out = retrieve(sim, q, g, np.array([1]), np.array([0, 1, 1, 0]), exclude=drop)
    assert np.isclose(out["ap"][0], 1 / 3)  # only g2 left, at rank 3 of the remaining
    s = summarize(out)
    assert s["n_queries"] == 1 and s["hit@1"] == 0


def test_flip_is_involution_and_features_shape():
    rng = np.random.default_rng(0)
    xy = rng.normal(size=(10, 55, 2)).astype(np.float32)
    valid = rng.random((10, 55)) > 0.2
    assert (FLIP_PERM[FLIP_PERM] == np.arange(55)).all()
    xa, va = augment(xy.copy(), valid.copy(), rng)
    assert (xa[~va] == 0).all()
    f, m = features(xy, valid)
    assert f.shape == (10, 55, 7) and m.shape == (10, 3)


@pytest.mark.parametrize("margin", [0.0, 0.3])
@pytest.mark.parametrize("arm", list(ARMS))
def test_arm_forward_backward_finite(arm, margin):
    model = RetrievalModel(arm, margin=margin).double()
    x = torch.randn(8, 64, 55, 7, dtype=torch.float64)
    x[:4] = x[0]  # identical clips -> zero distances must not give NaN grads
    masks = torch.rand(8, 64, 3) > 0.3
    masks[:, :, 1] = False  # left hand absent everywhere
    emb = model(x, masks)
    loss = model.loss(emb, torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]), unif=0.1)
    loss.backward()
    assert torch.isfinite(loss)
    for n, p in model.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), n
    if ARMS[arm][0] == "hyp":
        assert (emb.norm(dim=-1) * model.head.c.sqrt() < 1).all()


def test_margin_raises_loss_and_matches_geosign_sign():
    model = RetrievalModel("H-P", margin=0.3).double()
    emb = model(torch.randn(6, 64, 55, 7, dtype=torch.float64), torch.ones(6, 64, 3, dtype=torch.bool))
    y = torch.tensor([0, 0, 1, 1, 2, 2])
    with_margin = model.head.loss(emb, y)
    model.head.margin = None
    assert with_margin > model.head.loss(emb, y)  # +m on negatives makes the task harder


def test_token_attention_ignores_masked_frames():
    torch.manual_seed(1)
    model = RetrievalModel("H-T").double().eval()
    x = torch.randn(2, 64, 55, 7, dtype=torch.float64)
    masks = torch.ones(2, 64, 3, dtype=torch.bool)
    masks[:, 32:] = False
    emb = model(x, masks)
    attn_tokens = model.encoder.tokens.clone()
    # perturbing the transformer output at masked frames must not change embeddings
    head = model.head
    parts = (attn_tokens * masks[..., None]).sum(1) / masks[..., None].sum(1)
    noisy = attn_tokens.clone()
    noisy[:, 32:] += 5.0
    a = head(parts, attn_tokens, masks)
    b = head(parts, noisy, masks)
    assert torch.allclose(a, b, atol=1e-10)


def test_trial_sampler_structure(tmp_path, monkeypatch):
    import evaluate as ev

    monkeypatch.setattr(ev, "CACHE", str(tmp_path))
    pop = ev.Population.__new__(ev.Population)
    rng = np.random.default_rng(0)
    pop.name = "toy"
    pop.lab = np.repeat(np.arange(6), 8)
    pop.sig = rng.integers(0, 3, len(pop.lab))
    for n_gallery in (4, 1):
        for xs, n_way in [(x, w) for x in (False, True) for w in (None, 3)]:
            trials = pop.trials(n_gallery, xs, n_trials=5, n_way=n_way)
            again = pop.trials(n_gallery, xs, n_trials=5, n_way=n_way)  # reloaded from disk
            for (q, g), (q2, g2) in zip(trials, again):
                assert (q == q2).all() and (g == g2).all()
                if n_way:
                    assert len(q) <= n_way
                assert len(set(q) & set(g)) == 0
                assert len(set(pop.lab[q])) == len(q)  # one query per class
                for c, qq in zip(pop.lab[q], q):
                    gal = g[pop.lab[g] == c]
                    assert len(gal) == n_gallery
                    if xs:
                        assert (pop.sig[gal] != pop.sig[qq]).all()


def test_infonce_matches_loop():
    logits = torch.randn(6, 6, dtype=torch.float64)
    y = torch.tensor([0, 0, 1, 1, 1, 2])
    ref = []
    for i in range(6):
        neg = [j for j in range(6) if y[j] != y[i]]
        pos = [j for j in range(6) if j != i and y[j] == y[i]]
        if pos:
            ref.append(torch.stack([-logits[i, p] + torch.logsumexp(logits[i, [p] + neg], 0)
                                    for p in pos]).mean())
    assert torch.allclose(infonce_loss(logits, y), torch.stack(ref).mean())


@pytest.mark.parametrize("arm", ["S-G", "E-P", "H-P", "H-F", "S-T"])
@pytest.mark.parametrize("loss", ["infonce", "proxynca"])
def test_losses_finite(arm, loss):
    model = RetrievalModel(arm, loss=loss, n_classes=5).double()
    x = torch.randn(8, 64, 55, 7, dtype=torch.float64)
    masks = torch.rand(8, 64, 3) > 0.3
    model.head.double()
    emb = model.head(model.encoder(x, masks).double(), model.encoder.tokens.double(), model.encoder.token_masks)
    loss_v = model.head.loss(emb, torch.tensor([0, 0, 1, 1, 2, 2, 4, 4]))
    loss_v.backward()
    assert torch.isfinite(loss_v)
    if loss == "proxynca":
        assert model.head.proxies.grad is not None and torch.isfinite(model.head.proxies.grad).all()


def test_gloss_retrieval():
    q = torch.tensor([[1.0, 0.0]])
    g = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.5, 0.5], [0.0, 1.0]])
    sim = lambda a, b: a @ b.T
    # glosses: 0 -> {g0, g3}, 1 -> {g1, g2}, 2 -> {g4}; best per gloss 0.9, 0.8, 0.0
    out = retrieve_gloss(sim, q, g, np.array([1]), np.array([0, 1, 1, 0, 2]))
    assert out["hit@1"][0] == 0 and out["hit@5"][0] == 1
    assert np.isclose(out["rr"][0], 0.5) and np.isclose(out["dcg"][0], 1 / np.log2(3))
    drop = lambda idx, dev: torch.tensor([[True, False, False, True, False]])  # gloss 0 gone
    out = retrieve_gloss(sim, q, g, np.array([1]), np.array([0, 1, 1, 0, 2]), exclude=drop)
    assert out["hit@1"][0] == 1 and out["valid"][0]
    out = retrieve_gloss(sim, q, g, np.array([7]), np.array([0, 1, 1, 0, 2]))  # gloss not in gallery
    assert not out["valid"][0]


def _naive_metrics(sim, q_lab, g_lab, drop):
    """Reference implementation by explicit loops (one query at a time)."""
    out = {k: [] for k in ["hit@1", "hit@5", "hit@10", "ap", "rr", "rprec", "map@r", "valid"]}
    for i in range(sim.shape[0]):
        keep = [j for j in range(sim.shape[1]) if not drop[i, j]]
        order = sorted(keep, key=lambda j: -sim[i, j])
        rel = [int(g_lab[j] == q_lab[i]) for j in order]
        R = sum(rel)
        out["valid"].append(R > 0)
        for k in (1, 5, 10):
            out[f"hit@{k}"].append(any(rel[:k]))
        prec = [sum(rel[:n + 1]) / (n + 1) for n in range(len(rel))]
        out["ap"].append(sum(p for p, r in zip(prec, rel) if r) / max(R, 1))
        out["rr"].append(1 / (rel.index(1) + 1) if R else 0.0)
        out["rprec"].append(sum(rel[:R]) / R if R else 0.0)
        out["map@r"].append(sum(p for p, r in zip(prec[:R], rel[:R]) if r) / R if R else 0.0)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def _naive_gloss(sim, q_lab, g_lab, drop):
    ranks, valid = [], []
    for i in range(sim.shape[0]):
        best = {}
        for j in range(sim.shape[1]):
            if not drop[i, j]:
                best[g_lab[j]] = max(best.get(g_lab[j], -np.inf), sim[i, j])
        ok = q_lab[i] in best
        valid.append(ok)
        ranks.append(1 + sum(v > best[q_lab[i]] for v in best.values()) if ok else 1)
    return np.array(ranks, dtype=float), np.array(valid)


@pytest.mark.parametrize("seed", range(5))
def test_retrieval_matches_naive(seed):
    rng = np.random.default_rng(seed)
    nq, ng = 37, 61
    q = torch.tensor(rng.normal(size=(nq, 6)))
    g = torch.tensor(rng.normal(size=(ng, 6)))
    q_lab, g_lab = rng.integers(0, 9, nq), rng.integers(0, 9, ng)
    drop = rng.random((nq, ng)) < 0.25
    drop[0, g_lab == q_lab[0]] = True  # one query with no positive left
    sim_fn = lambda a, b: a @ b.T
    excl = lambda idx, dev: torch.as_tensor(drop[idx], device=dev)
    fast = retrieve(sim_fn, q, g, q_lab, g_lab, excl, chunk=8)  # several chunks
    ref = _naive_metrics((q @ g.T).numpy(), q_lab, g_lab, drop)
    for k in ref:
        assert np.allclose(fast[k].astype(float), ref[k]), k
    fast_g = retrieve_gloss(sim_fn, q, g, q_lab, g_lab, excl, chunk=8)
    rank, valid = _naive_gloss((q @ g.T).numpy(), q_lab, g_lab, drop)
    assert (fast_g["valid"] == valid).all()
    v = valid
    assert np.allclose(fast_g["rr"][v], 1 / rank[v])
    assert np.allclose(fast_g["dcg"][v], 1 / np.log2(1 + rank[v]))
    assert np.allclose(fast_g["hit@5"][v], rank[v] <= 5)


def test_part_sep_isolates_parts():
    """D6: with part_sep, changing the hands leaves the body vector unchanged (and vice versa);
    without it the body vector changes. A part absent from the whole clip must not give NaN."""
    from model import Encoder
    torch.manual_seed(0)
    x = torch.randn(2, 64, 55, 7)
    masks = torch.ones(2, 64, 3, dtype=torch.bool)
    masks[1, :, 1] = False                       # clip 1: left hand never visible
    x2 = x.clone()
    x2[:, :, 0:42] += torch.randn(2, 64, 42, 7)  # perturb both hands
    for sep in (True, False):
        enc = Encoder(part_sep=sep).eval()
        with torch.no_grad():
            a, b = enc(x, masks), enc(x2, masks)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        body_moved = (a[:, 0] - b[:, 0]).abs().max().item()
        if sep:
            assert body_moved < 1e-5
            x3 = x.clone()
            x3[:, :, 42:55] += 1.0                # perturb the body: hands unchanged
            with torch.no_grad():
                c = enc(x3, masks)
            assert (a[:, 1:] - c[:, 1:]).abs().max().item() < 1e-5
        else:
            assert body_moved > 1e-3


def test_late_joint_last_schedule():
    """D44: layers 1-3 within-part and layer 4 joint. A forced W W W W schedule equals part_sep; with the joint last
    layer the hands reach the body vector; the parameters are those of the part_sep encoder."""
    from model import Encoder
    torch.manual_seed(0)
    x = torch.randn(2, 64, 55, 7)
    masks = torch.ones(2, 64, 3, dtype=torch.bool)
    masks[1, :, 1] = False
    x2 = x.clone()
    x2[:, :, 0:42] += torch.randn(2, 64, 42, 7)
    sep, late = Encoder(part_sep=True).eval(), Encoder(part_sep=True, late_joint_last=True).eval()
    late.load_state_dict(sep.state_dict())
    with torch.no_grad():
        a, b = late(x, masks), late(x2, masks)
        assert late.executed == "layers:WWWJ"
        assert torch.isfinite(a).all() and (a[:, 0] - b[:, 0]).abs().max().item() > 1e-3
        late.schedule = "WWWW"
        assert (late(x, masks) - sep(x, masks)).abs().max().item() < 1e-5
    with pytest.raises(AssertionError):
        Encoder(part_sep=False, late_joint_last=True)


def test_backbones_and_feature_drop():
    """D40, D42: graph encoders give the part vectors of Encoder; a dropped feature group has no effect on the output."""
    from model import GCNEncoder, RetrievalModel, SLGCNEncoder
    torch.manual_seed(0)
    x, masks = torch.randn(2, 64, 55, 7), torch.ones(2, 64, 3, dtype=torch.bool)
    with torch.no_grad():
        for enc in (GCNEncoder(), SLGCNEncoder()):
            assert enc.eval()(x, masks).shape == (2, 3, 256)
        for name, ch in (("rel", [2, 3]), ("vel", [4, 5]), ("valid", [6])):
            m = RetrievalModel("H-G", part_sep=True, loss="infonce", feat_drop=name).eval()
            y, z = x.clone(), x.clone()
            y[..., ch] += 1.0
            z[..., 0] += 1.0
            e = [m(v, masks) for v in (x, y, z)]
            assert torch.equal(e[0], e[1]) and not torch.equal(e[0], e[2]), name


def test_ce_loss_shapes_and_grad():
    """D9: the plain classifier loss runs for global and part heads and trains the classifier."""
    torch.manual_seed(0)
    for arm in ("S-G", "E-G", "H-F"):
        m = RetrievalModel(arm, loss="ce", n_classes=7)
        x, masks = torch.randn(8, 64, 55, 7), torch.ones(8, 64, 3, dtype=torch.bool)
        y = torch.randint(0, 7, (8,))
        loss = m.loss(m(x, masks), y)
        assert torch.isfinite(loss)
        loss.backward()
        assert m.head.classifier.weight.grad.abs().sum() > 0

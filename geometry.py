"""Poincare-ball operations (curvature -c, c > 0) and pairwise similarities.

All functions work on the last dimension and broadcast over the rest.
Hyperbolic math should be called in float32 or float64.
"""
import torch

EPS = 1e-7


def _norm(x, keepdim=True):
    return x.norm(dim=-1, keepdim=keepdim).clamp_min(EPS)


def clip_tangent(v, c, r=2.3):
    """Feature clipping (Guo et al., 2022): bound sqrt(c)*|v| <= r so that
    the mapped radius is at most tanh(r)/sqrt(c) (~0.98 of the boundary)."""
    limit = r / c.sqrt()
    return v * (limit / _norm(v)).clamp(max=1.0)


def expmap0(v, c):
    sc = c.sqrt()
    n = _norm(v)
    return torch.tanh(sc * n) * v / (sc * n)


def logmap0(x, c):
    sc = c.sqrt()
    n = _norm(x)
    return torch.atanh((sc * n).clamp(max=1 - 1e-6)) * x / (sc * n)


def mobius_add(x, y, c):
    xy = (x * y).sum(-1, keepdim=True)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    den = 1 + 2 * c * xy + c * c * x2 * y2
    return num / den.clamp_min(EPS)


def lambda_x(x, c):
    return 2 / (1 - c * (x * x).sum(-1, keepdim=True)).clamp_min(EPS)


def expmap(x, v, c):
    sc = c.sqrt()
    n = _norm(v)
    second = torch.tanh(sc * lambda_x(x, c) * n / 2) * v / (sc * n)
    return mobius_add(x, second, c)


def logmap(x, y, c):
    sc = c.sqrt()
    sub = mobius_add(-x, y, c)
    n = _norm(sub)
    return 2 / (sc * lambda_x(x, c)) * torch.atanh((sc * n).clamp(max=1 - 1e-6)) * sub / n


def dist(x, y, c):
    """Geodesic distance between matching points (broadcasting)."""
    sc = c.sqrt()
    n = mobius_add(-x, y, c).norm(dim=-1)
    return 2 / sc * torch.atanh((sc * n).clamp(max=1 - 1e-6))


def dist0(x, c):
    sc = c.sqrt()
    return 2 / sc * torch.atanh((sc * x.norm(dim=-1)).clamp(max=1 - 1e-6))


def project(x, c, max_rel=1 - 1e-5):
    """Pull points that numerically left the ball back inside."""
    limit = max_rel / c.sqrt()
    return x * (limit / _norm(x)).clamp(max=1.0)


def pairwise_dist(x, y, c):
    """[N, D] x [M, D] -> [N, M] geodesic distances via the arccosh form."""
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True).T
    sq = (x2 + y2 - 2 * x @ y.T).clamp_min(0)
    arg = 1 + 2 * c * sq / ((1 - c * x2) * (1 - c * y2)).clamp_min(EPS)
    return torch.acosh(arg.clamp_min(1 + 1e-6)) / c.sqrt()


def gyromidpoint(x, w, c):
    """Weighted gyromidpoint of points x [..., P, D] with weights w [..., P]."""
    lam = lambda_x(x, c)  # [..., P, 1]
    w = w.unsqueeze(-1)
    m = (w * lam * x).sum(-2) / (w * (lam - 1)).sum(-2).clamp_min(EPS)
    # Mobius scalar multiplication by 1/2
    sc = c.sqrt()
    n = _norm(m)
    return torch.tanh(0.5 * torch.atanh((sc * n).clamp(max=1 - 1e-6))) * m / (sc * n)


def frechet_mean(x, w, c, iters=5):
    """Weighted Frechet (Karcher) mean of x [..., P, D], weights w [..., P]
    summing to one. Starts at the gyromidpoint and takes `iters` Riemannian
    gradient steps (step size 1), each differentiable."""
    mu = gyromidpoint(x, w, c)
    for _ in range(iters):
        v = (w.unsqueeze(-1) * logmap(mu.unsqueeze(-2), x, c)).sum(-2)
        mu = project(expmap(mu, v, c), c)
    return mu

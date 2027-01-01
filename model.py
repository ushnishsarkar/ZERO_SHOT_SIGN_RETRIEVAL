"""Shared pose encoder and the seven embedding heads under comparison.

Encoder: per-frame MLP per part (body, left hand, right hand) -> one
transformer over all part tokens of all frames -> masked mean pool per part.

Heads, full factorial geometry {S sphere, E euclidean, H hyperbolic} x
aggregation:
    *-G : one global embedding
    *-P : one embedding per part, product-space similarity
    *-F : part embeddings merged by a weighted barycenter (H: Frechet mean,
          E: arithmetic mean, S: normalized mean); weights softmax(2|v|) of
          the scaled tangent norm v, which equals softmax(dist0) on the ball,
          so all three geometries weight parts by the same quantity
    *-T : Geo-Sign's "token" method: each part summary queries that part's
          frame tokens by attention with -geodesic-distance scores, affine
          keys (M v + b, Mobius on the ball, renormalized on the sphere) and
          a weighted-barycenter output
    G-R           : Geo-Sign's actual design: retrieval on the sphere (S-G),
                    with an auxiliary H-F loss as a regulariser,
                    loss = alpha * main + (1 - alpha) * hyperbolic
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import geometry as geo
import data
from data import N_CH, PARTS
from metrics import infonce_loss, supcon_loss, uniformity_loss

GEOMETRIES = {"S": "sphere", "E": "euclid", "H": "hyp"}
AGGS = {"G": "global", "P": "parts", "F": "frechet", "T": "token"}
ARMS = {f"{g}-{a}": (geometry, agg) for g, geometry in GEOMETRIES.items() for a, agg in AGGS.items()}
ARMS["G-R"] = ("sphere", "global")  # + auxiliary hyperbolic Frechet head


class Encoder(nn.Module):
    def __init__(self, d=256, layers=4, heads=8, dropout=0.1, part_sep=False, late_joint_last=False):
        super().__init__()
        # part_sep (plan deviation D6): tokens attend only to tokens of the same part,
        # so each part vector depends on that articulator alone; part_sep="hands" (D24) blocks only body-hand attention
        self.part_sep = part_sep
        # D44: late_joint_last (needs part_sep=True): layers 1..L-1 within-part (W), the last layer joint (J) over the
        # observed tokens of the clip; same layers, parameters and final norm. schedule: tests only, forces a layer schedule
        assert not late_joint_last or part_sep is True, "late_joint_last needs part_sep=True"
        self.late_joint_last, self.schedule = bool(late_joint_last), None
        self.executed = None  # attention schedule run by the last scheduled forward
        self.slices = list(PARTS.values())
        self.embed = nn.ModuleList(
            nn.Sequential(nn.Linear((s.stop - s.start) * N_CH, d), nn.GELU(), nn.Linear(d, d))
            for s in self.slices)
        self.part_emb = nn.Parameter(torch.zeros(len(self.slices), d))
        self.time_emb = nn.Parameter(torch.zeros(data.T_OUT, d))  # clip length (frames), set by train.py --frames
        self.absent = nn.Parameter(torch.zeros(len(self.slices), d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.part_emb, std=0.02)
        nn.init.normal_(self.time_emb, std=0.02)

    def forward(self, x, masks):
        """x [B, T, 55, C], masks [B, T, P] -> part vectors [B, P, d]."""
        B, T = x.shape[:2]
        tokens = torch.stack([emb(x[:, :, s].flatten(2)) for emb, s in zip(self.embed, self.slices)], 2)
        tokens = tokens + self.part_emb + self.time_emb[:T, None]
        tokens = tokens.flatten(1, 2)                     # [B, T*P, d]
        if self.late_joint_last or self.schedule:      # D44
            L = len(self.transformer.layers)
            h = self.norm(self.scheduled(tokens, masks, self.schedule or "W" * (L - 1) + "J"))
        elif self.part_sep:
            P = masks.shape[2]
            keep = (masks | ~masks.any(1, keepdim=True)).flatten(1, 2)  # no part fully masked
            part = torch.arange(T * P, device=x.device) % P
            block = part[:, None] != part[None, :]                     # True = may not attend
            if self.part_sep == "hands":                               # D24: left and right hand may attend
                hand = part >= 1                                       # to each other (PARTS: body, left, right)
                block = block & ~(hand[:, None] & hand[None, :])
            h = self.norm(self.transformer(tokens, mask=block, src_key_padding_mask=~keep))
        else:
            keep = masks.flatten(1, 2)
            keep = keep | ~keep.any(1, keepdim=True)          # never fully masked
            h = self.norm(self.transformer(tokens, src_key_padding_mask=~keep))
        h = h.view(B, T, -1, h.shape[-1])
        self.tokens, self.token_masks = h, masks  # for token-attention heads
        m = masks.unsqueeze(-1).to(h.dtype)
        count = m.sum(1)
        pooled = (h * m).sum(1) / count.clamp_min(1)
        return torch.where(count > 0, pooled, self.absent.to(h.dtype))

    def scheduled(self, tokens, masks, schedule):
        """D44: run the stack's own layers one by one with a per-layer mask. tokens [B, T*P, d] (time-major, token
        i = P*t + r), masks [B, T, P] = the original observation mask (unchanged). W: keys of the query's part that are
        observed, or all of that part's keys if it is absent from the whole clip; J: the observed keys of the clip, or all
        keys if the clip has none. Masks are converted exactly as nn.TransformerEncoder.forward converts them."""
        B, T, P = masks.shape
        assert len(schedule) == len(self.transformer.layers) and set(schedule) <= {"W", "J"}, schedule
        assert self.transformer.norm is None                 # the encoder applies self.norm once, after the last layer
        part = torch.arange(T * P, device=tokens.device) % P
        block_w = part[:, None] != part[None, :]             # True = may not attend
        keep_w = (masks | ~masks.any(1, keepdim=True)).flatten(1, 2)
        raw = masks.flatten(1, 2)
        keep_j = raw | ~raw.any(1, keepdim=True)           # from the raw mask: W's per-part fallback is never carried into J
        conv = lambda mk, other, name: F._canonical_mask(mask=mk, mask_name=name, other_type=other, other_name="mask",
                                                          target_type=tokens.dtype, check_other=False)
        w_mask = conv(block_w, None, "mask")
        w_pad = conv(~keep_w, F._none_or_dtype(w_mask), "src_key_padding_mask")
        j_pad = conv(~keep_j, None, "src_key_padding_mask")
        h = tokens
        for layer, kind in zip(self.transformer.layers, schedule):
            if kind == "W":
                h = layer(h, src_mask=w_mask, is_causal=False, src_key_padding_mask=w_pad)
            else:
                h = layer(h, src_mask=None, is_causal=False, src_key_padding_mask=j_pad)
        self.executed = "layers:" + schedule
        return h


# D40: MediaPipe graph over our 55 joints (left hand 0-20, right hand 21-41, body 42-54 = pose
# 0 nose, 2/5 eyes, 7/8 ears, 9/10 mouth, 11/12 shoulders, 13/14 elbows, 15/16 wrists)
_HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
         (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
GRAPH55 = ([(b, a) for a, b in _HAND] + [(21 + b, 21 + a) for a, b in _HAND]          # fingers -> wrist
           + [(0, 53), (21, 54)]                                                       # hand root -> pose wrist
           + [(53, 51), (51, 49), (54, 52), (52, 50)]                                  # arms -> shoulders
           + [(49, 42), (50, 42)]                                                      # shoulders -> nose
           + [(43, 42), (44, 42), (45, 43), (46, 44), (47, 42), (48, 42)])             # face -> nose


class GCNEncoder(nn.Module):
    """D40 same-data baseline: OpenHands ST-GCN (trained from scratch) on the H-G input
    [B, T, 55, C]; node features are averaged over time and over each part's joints,
    giving the same [B, P, d] part vectors as Encoder (masks unused, missing joints are 0)."""

    def __init__(self, d=256):
        super().__init__()
        from omegaconf import OmegaConf
        from third_party.openhands.st_gcn import STGCN
        self.net = STGCN(in_channels=N_CH, graph_args=OmegaConf.create(
            {"num_nodes": 55, "center": 42, "inward_edges": [list(e) for e in GRAPH55]}),
            edge_importance_weighting=True, n_out_features=d)
        self.slices = list(PARTS.values())
        self.tokens, self.token_masks = None, None

    def forward(self, x, masks):
        net = self.net
        N, T, V, C = x.shape
        h = x.permute(0, 2, 3, 1).reshape(N, V * C, T)          # as STGCN.forward, without its final pool
        h = net.data_bn(h).view(N, V, C, T).permute(0, 2, 3, 1).contiguous()   # [N, C, T, V]
        for gcn, imp in zip(net.st_gcn_networks, net.edge_importance):
            h, _ = gcn(h, net.A * imp)
        h = h.mean(2)                                            # [N, d, V]
        return torch.stack([h[:, :, s].mean(-1) for s in self.slices], 1)      # [N, P, d]


class SLGCNEncoder(nn.Module):
    """D42 matched baseline: OpenHands DecoupledGCN (SL-GCN, trained from scratch) on the H-G input
    [B, T, 55, C], same 55-node graph as GCNEncoder. Native block sequence, decoupled adjacency,
    residuals, attention and DropGraph (keep_prob 1.0 for l1-l6 and 0.9 for l7-l10, active only in
    training, as in DecoupledGCN.forward). The l10 map [B, 256, T/4, 55] is averaged over time and
    over each part's joints, giving the same [B, P, d] part vectors (masks unused, missing joints are 0)."""

    KEEP_PROB = 0.9

    def __init__(self, d=256):
        super().__init__()
        from omegaconf import OmegaConf
        from third_party.openhands.decoupled_gcn import DecoupledGCN
        self.net = DecoupledGCN(in_channels=N_CH, graph_args=OmegaConf.create(
            {"num_nodes": 55, "inward_edges": [list(e) for e in GRAPH55]}), n_out_features=d)
        self.slices = list(PARTS.values())
        self.tokens, self.token_masks = None, None

    def feature_map(self, x):
        net = self.net
        N, T, V, C = x.shape
        h = x.permute(0, 2, 3, 1).reshape(N, V * C, T)          # as DecoupledGCN.forward, without its final pool
        h = net.data_bn(h).view(N, V, C, T).permute(0, 2, 3, 1).contiguous()   # [N, C, T, V]
        for i in range(1, 11):
            h = getattr(net, f"l{i}")(h, 1.0 if i <= 6 else self.KEEP_PROB)
        return h                                                 # [N, d, T/4, V]

    def forward(self, x, masks):
        h = self.feature_map(x).mean(2)                          # [N, d, V]
        return torch.stack([h[:, :, s].mean(-1) for s in self.slices], 1)      # [N, P, d]


# D40 input-feature ablation: channels of data.features [xy 0:2, offset 2:4, displacement 4:6, valid 6]
FEAT_CH = {"none": [], "rel": [2, 3], "vel": [4, 5], "valid": [6]}


class Head(nn.Module):
    """Maps part vectors to embeddings and defines the similarity used by
    both the loss (logits = similarity / tau) and retrieval ranking."""

    def __init__(self, geometry, agg, d=256, dim=128, init_c=1.0, init_tau=0.1, init_scale=0.15,
                 margin=0.0, loss="supcon", n_classes=0, clip_r=2.3):
        super().__init__()
        self.geometry, self.agg, self.loss_name = geometry, agg, loss
        self.clip_r = clip_r  # D16: norm bound sqrt(c)|v| <= clip_r (2.3 everywhere else)
        n_parts = len(PARTS)
        if agg == "global":
            self.proj = nn.ModuleList([nn.Linear(n_parts * d, dim)])
        else:
            self.proj = nn.ModuleList(nn.Linear(d, dim) for _ in range(n_parts))
        self.log_tau = nn.Parameter(torch.tensor(float(init_tau)).log())
        if geometry != "sphere" or agg in ("frechet", "token"):
            # (on the sphere the scale only sets the barycenter weights / token values)
            # projections start with norm ~6 (at dim 128, growing as sqrt(dim));
            # scale them to ~1 so points begin mid-ball rather than all on the
            # clipping shell, whatever the embedding dimension
            init_scale = init_scale * (128 / dim) ** 0.5
            self.log_scale = nn.Parameter(torch.full((len(self.proj),), float(init_scale)).log())
        if geometry == "hyp":
            # softplus parameterization keeps c > 0
            self.c_raw = nn.Parameter(torch.tensor(float(init_c)).expm1().log())
        if agg == "token":
            # Mobius affine key transform (M (x) v) (+) b, as in Geo-Sign; b is
            # stored in the tangent space at the origin so no manifold
            # parameter is needed
            self.key_M = nn.Parameter(torch.eye(dim))
            self.key_b = nn.Parameter(torch.zeros(dim))
            self.log_tau_attn = nn.Parameter(torch.zeros(()))
        # Geo-Sign's learnable additive margin on negative logits (0 = off)
        self.margin = nn.Parameter(torch.tensor(float(margin))) if margin > 0 else None
        if loss == "proxynca":
            # one proxy per training class, stored in the tangent space at the
            # origin (|t| ~ 1) and mapped into the head's geometry like an
            # embedding, with one slot per embedding slot (1 or 3 parts)
            slots = 1 if agg in ("global", "frechet") else n_parts
            self.proxies = nn.Parameter(torch.randn(n_classes, slots, dim) / dim ** 0.5)
        if loss == "ce":
            # plan deviation D9: plain softmax classifier on the raw projection z (as in
            # PF-ASL, Vandendriessche et al. 2025); retrieval still uses the head's geometry
            self.classifier = nn.Linear((1 if agg == "global" else n_parts) * dim, n_classes)  # input: z of all slots

    @property
    def c(self):
        return F.softplus(self.c_raw).clamp(1e-3, 10.0)

    @property
    def tau(self):
        return self.log_tau.exp().clamp(0.01, 1.0)

    def forward(self, parts, tokens=None, token_masks=None):
        """parts [B, P, d] -> embeddings [B, P', dim] (P' = 1 or 3), fp32.
        tokens [B, T, P, d] / token_masks [B, T, P] are used by agg="token"."""
        parts = parts.to(self.log_tau.dtype)  # fp32 in training, even under autocast
        if self.agg == "global":
            z = self.proj[0](parts.flatten(1)).unsqueeze(1)
        else:
            z = torch.stack([p(parts[:, i]) for i, p in enumerate(self.proj)], 1)
        self.tangent = z  # pre-geometry features, used by the uniformity term
        v = None
        if hasattr(self, "log_scale"):
            v = geo.clip_tangent(z * self.log_scale.exp()[:, None], self.curv(), self.clip_r)
        h = self.to_manifold(z, v)
        if self.agg == "frechet":
            # 2|v| = dist0(h) on the ball, the same weighting in every geometry
            w = torch.softmax(2 * v.norm(dim=-1), dim=1)
            self.stats["weights"] = w.mean(0).detach()
            h = self.barycenter(h, w).unsqueeze(1)
        if self.agg == "token":
            h = self.token_attention(h, tokens.to(h.dtype), token_masks)
        return h

    def curv(self):
        """Curvature magnitude used for clipping (1 outside the ball)."""
        return self.c if self.geometry == "hyp" else torch.ones((), device=self.log_tau.device)

    def to_manifold(self, z, v):
        """Raw projections z (and their scaled, clipped tangents v) -> points."""
        if self.geometry == "sphere":
            self.stats = {}
            return F.normalize(z, dim=-1)
        c = self.curv()
        self.stats = {"clipped": ((z * self.log_scale.exp()[:, None]).norm(dim=-1) * c.sqrt()
                                  >= self.clip_r - 1e-4).float().mean().detach()}
        if self.geometry == "euclid":
            # same norm bound as the hyperbolic arms at the initial c=1
            self.stats["radius"] = v.norm(dim=-1).mean(0).detach()
            return v
        h = geo.expmap0(v, c)
        # radius = geodesic distance from the origin, per part (or global)
        self.stats.update(radius=geo.dist0(h, c).mean(0).detach(),
                          rel_norm=(h.norm(dim=-1) * c.sqrt()).max().detach())
        return h

    def barycenter(self, x, w):
        """Weighted barycenter of points x [..., N, D] with weights w [..., N]."""
        if self.geometry == "hyp":
            return geo.frechet_mean(x, w, self.c) if x.dim() == 3 else \
                geo.project(geo.gyromidpoint(x, w, self.c), self.c)
        mean = (w.unsqueeze(-1) * x).sum(-2)
        return F.normalize(mean, dim=-1) if self.geometry == "sphere" else mean

    def geodesic(self, x, y):
        """Elementwise geodesic distance (broadcasting)."""
        if self.geometry == "hyp":
            return geo.dist(x, y, self.c)
        if self.geometry == "sphere":
            return torch.acos((x * y).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6))
        return ((x - y).pow(2).sum(-1) + 1e-12).sqrt()

    def token_attention(self, queries, tokens, masks):
        """Geo-Sign token method, unimodal: each part's summary [B, P, D]
        attends over that part's frame tokens [B, T, P, d]; scores are
        negative geodesic distances to affine-transformed keys and the output
        is the attention-weighted barycenter of the values (gyromidpoint on
        the ball, as in Geo-Sign)."""
        z = torch.stack([p(tokens[:, :, i]) for i, p in enumerate(self.proj)], 1)  # [B, P, T, D]
        c = self.curv()
        v = geo.clip_tangent(z * self.log_scale.exp()[:, None, None], c, self.clip_r)
        if self.geometry == "hyp":
            vals = geo.expmap0(v, c)
            k = geo.expmap0(v @ self.key_M.T, c)
            k = geo.project(geo.mobius_add(k, geo.expmap0(self.key_b, c), c), c)
        elif self.geometry == "euclid":
            vals, k = v, v @ self.key_M.T + self.key_b
        else:
            vals = F.normalize(z, dim=-1)
            k = F.normalize(vals @ self.key_M.T + self.key_b, dim=-1)
        scores = -self.geodesic(queries.unsqueeze(2), k) / self.log_tau_attn.exp()
        m = masks.transpose(1, 2)                                   # [B, P, T]
        has = m.any(-1, keepdim=True)
        scores = scores.masked_fill(~(m | ~has), float("-inf"))
        attn = torch.softmax(scores, -1)
        ctx = self.barycenter(vals, attn)
        self.stats["attn_entropy"] = -(attn * attn.clamp_min(1e-12).log()).sum(-1).mean(0).detach()
        # parts never visible in the clip keep their (absent-token) summary
        return torch.where(has, ctx, queries)

    def proxy_points(self):
        t = self.proxies
        if self.geometry == "sphere":
            return F.normalize(t, dim=-1)
        c = self.curv()
        t = geo.clip_tangent(t, c, self.clip_r)
        return t if self.geometry == "euclid" else geo.expmap0(t, c)

    def loss(self, emb, labels):
        """supcon / infonce over the batch, or proxynca against class
        proxies (ProxyNCA++ form: softmax cross-entropy over all proxies)."""
        if self.loss_name == "ce":
            return F.cross_entropy(self.classifier(self.tangent.flatten(1)), labels)
        if self.loss_name == "proxynca":
            logits = self.similarity(emb, self.proxy_points()) / self.tau
            others = torch.arange(logits.shape[1], device=labels.device)[None, :]
        else:
            logits = self.similarity(emb, emb) / self.tau
            others = labels[None, :]
        if self.margin is not None:
            logits = logits + self.margin.clamp_min(0) * (labels[:, None] != others)
        if self.loss_name == "proxynca":
            return F.cross_entropy(logits, labels)
        return (infonce_loss if self.loss_name == "infonce" else supcon_loss)(logits, labels)

    def similarity(self, q, g):
        """q [N, P', dim], g [M, P', dim] -> [N, M] (higher = closer)."""
        if self.geometry == "sphere":
            return torch.einsum("npd,mpd->nm", q, g) / q.shape[1]
        sq = 0
        for i in range(q.shape[1]):
            if self.geometry == "euclid":
                x, y = q[:, i], g[:, i]
                sq = sq + ((x * x).sum(-1, keepdim=True) + (y * y).sum(-1)[None] - 2 * x @ y.T).clamp_min(0)
            else:
                sq = sq + geo.pairwise_dist(q[:, i], g[:, i], self.c.to(q.dtype)).pow(2)
        return -(sq.clamp_min(1e-12)).sqrt()


class RetrievalModel(nn.Module):
    def __init__(self, arm, alpha=0.7, part_sep=False, late_joint_last=False, backbone="transformer", feat_drop="none",
                 **head_kw):
        super().__init__()
        geometry, agg = ARMS[arm]
        self.arm, self.alpha = arm, alpha
        self.feat_ch = FEAT_CH[feat_drop]                     # D40: zeroed in training and evaluation
        assert backbone == "transformer" or (agg == "global" and not late_joint_last), "graph encoders: global head only"
        self.encoder = (GCNEncoder() if backbone == "stgcn" else SLGCNEncoder() if backbone == "slgcn" else
                        Encoder(part_sep=part_sep, late_joint_last=late_joint_last))
        self.head = Head(geometry, agg, **head_kw)
        self.aux = Head("hyp", "frechet", **head_kw) if arm == "G-R" else None

    def forward(self, x, masks):
        """Retrieval embeddings. The encoder runs under bf16 autocast, the
        heads in fp32. In training mode the auxiliary embedding is kept."""
        if self.feat_ch:
            x = x.clone()
            x[..., self.feat_ch] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            parts = self.encoder(x, masks)
        emb = self.head(parts, self.encoder.tokens, self.encoder.token_masks)
        if self.aux is not None and self.training:
            self.aux_emb = self.aux(parts)
        return emb

    def loss(self, emb, labels, unif=0.0):
        loss = self.head.loss(emb, labels)
        if unif > 0:
            loss = loss + unif * uniformity_loss(self.head.tangent)
        if self.aux is not None:
            loss = self.alpha * loss + (1 - self.alpha) * self.aux.loss(self.aux_emb, labels)
        return loss

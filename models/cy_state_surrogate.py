"""GL(4,Z)-invariant State Surrogate models (v1 and lossless v2) and Top-Heavy ranking losses.

Unlike delta MoveScorers (parent, removed, added) that leak jump distance and fall into the
small-jump risk-aversion trap, State Surrogates score each candidate child state s' solely
from its own GL(4,Z)-invariant 2-face triangulation geometry.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from core.two_face_geometry_v2 import (
    NUM_EDGE_FEATURES_V2, NUM_FACE_FEATURES_V2, NUM_FACET_FEATURES_V2,
    NUM_PF_EDGE_FEATURES_V2, NUM_POINT_FEATURES_V2,
)
from core.two_face_invariant_features import NUM_FACE_FEATURES, NUM_POINT_FEATURES


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def _scatter_sum(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    return src.new_zeros((size, src.size(-1))).index_add(0, index, src)


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    total = _scatter_sum(src, index, size)
    cnt = torch.bincount(index, minlength=size).to(src.dtype).unsqueeze(-1).clamp_min(1.0)
    return total / cnt


def _scatter_max(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    if src.size(0) == 0:
        return src.new_zeros((size, src.size(-1)))
    out = src.new_zeros((size, src.size(-1)))
    has = torch.bincount(index, minlength=size) > 0
    if not has.all():
        # scatter_reduce with include_self=False leaves empty targets as 0 when initialized to 0
        pass
    return out.scatter_reduce(0, index.unsqueeze(-1).expand_as(src), src, reduce="amax", include_self=False)


class _EdgePointLayer(nn.Module):
    """Pre-LayerNorm edge-conditioned MPNN with sum/mean/max aggregation over merged point graph."""

    def __init__(self, channels: int, edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.edge_proj = nn.Linear(edge_dim, channels) if edge_dim > 0 else None
        in_msg = 3 * channels if edge_dim > 0 else 2 * channels
        self.message = _mlp(in_msg, channels, channels, dropout=dropout)
        self.update = _mlp(4 * channels, channels, channels, dropout=dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None) -> torch.Tensor:
        if edge_index.size(1) == 0:
            return h
        src, dst = edge_index
        hn = self.norm(h)
        if self.edge_proj is not None and edge_attr is not None:
            e = F.silu(self.edge_proj(edge_attr))
            msg = self.message(torch.cat((hn[src], hn[dst], e), dim=-1))
        else:
            msg = self.message(torch.cat((hn[src], hn[dst]), dim=-1))
        n = h.size(0)
        total = _scatter_sum(msg, dst, n)
        mean = _scatter_mean(msg, dst, n)
        maximum = _scatter_max(msg, dst, n)
        return h + self.update(torch.cat((hn, total, mean, maximum), dim=-1))


class _BipartitePrimalDualLayer(nn.Module):
    """Alternating Point <-> Facet message passing using pairing edges <u_F, v> <= 1."""

    def __init__(self, channels: int, pf_edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.pt_norm = nn.LayerNorm(channels)
        self.fac_norm = nn.LayerNorm(channels)
        self.edge_proj = nn.Linear(pf_edge_dim, channels)
        self.p2f_msg = _mlp(3 * channels, channels, channels, dropout=dropout)
        self.f_upd = _mlp(3 * channels, channels, channels, dropout=dropout)
        self.f2p_msg = _mlp(3 * channels, channels, channels, dropout=dropout)
        self.p_upd = _mlp(3 * channels, channels, channels, dropout=dropout)

    def forward(self, h_pt: torch.Tensor, h_fac: torch.Tensor,
                pf_edge_index: torch.Tensor, pf_edge_attr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if pf_edge_index.size(1) == 0:
            return h_pt, h_fac
        pt_idx, fac_idx = pf_edge_index
        e = F.silu(self.edge_proj(pf_edge_attr))

        pt_n = self.pt_norm(h_pt)
        fac_n = self.fac_norm(h_fac)
        m_p2f = self.p2f_msg(torch.cat((pt_n[pt_idx], fac_n[fac_idx], e), dim=-1))
        f_mean = _scatter_mean(m_p2f, fac_idx, h_fac.size(0))
        f_max = _scatter_max(m_p2f, fac_idx, h_fac.size(0))
        h_fac_new = h_fac + self.f_upd(torch.cat((fac_n, f_mean, f_max), dim=-1))

        fac_n2 = self.fac_norm(h_fac_new)
        m_f2p = self.f2p_msg(torch.cat((fac_n2[fac_idx], pt_n[pt_idx], e), dim=-1))
        p_mean = _scatter_mean(m_f2p, pt_idx, h_pt.size(0))
        p_max = _scatter_max(m_f2p, pt_idx, h_pt.size(0))
        h_pt_new = h_pt + self.p_upd(torch.cat((pt_n, p_mean, p_max), dim=-1))
        return h_pt_new, h_fac_new


class _EdgeTriangleDualLayer(nn.Module):
    """Triangle-dual message passing carrying interior edge Mori circuit attributes."""

    def __init__(self, channels: int, edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.edge_proj = nn.Linear(edge_dim, channels) if edge_dim > 0 else None
        in_msg = 3 * channels if edge_dim > 0 else 2 * channels
        self.message = _mlp(in_msg, channels, channels, dropout=dropout)
        self.update = _mlp(3 * channels, channels, channels, dropout=dropout)

    def forward(self, z: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None) -> torch.Tensor:
        if edge_index.size(1) == 0:
            return z
        src, dst = edge_index
        zn = self.norm(z)
        if self.edge_proj is not None and edge_attr is not None:
            e = F.silu(self.edge_proj(edge_attr))
            msg = self.message(torch.cat((zn[src], zn[dst], e), dim=-1))
        else:
            msg = self.message(torch.cat((zn[src], zn[dst]), dim=-1))
        t = z.size(0)
        mean = _scatter_mean(msg, dst, t)
        maximum = _scatter_max(msg, dst, t)
        return z + self.update(torch.cat((zn, mean, maximum), dim=-1))


class _ScaleInvariantReadout(nn.Module):
    """Mean + Max + Gated-Attention pooling plus log1p(count), invariant across h11 sizes."""

    def __init__(self, channels: int, readout_type: str = "scale_invariant", dropout: float = 0.0):
        super().__init__()
        self.readout_type = readout_type
        self.phi = _mlp(channels, channels, channels, dropout=dropout)
        if readout_type == "scale_invariant":
            self.att_gate = nn.Linear(channels, 1)
            self.norm = nn.LayerNorm(3 * channels)
            self.rho = _mlp(3 * channels + 1, channels, channels, dropout=dropout)
        elif readout_type == "sum":
            self.rho = _mlp(channels + 1, channels, channels, dropout=dropout)
        else:
            raise ValueError(f"Unknown readout_type: {readout_type!r}")

    def forward(self, faces: torch.Tensor, face_graph: torch.Tensor,
                face_counts: torch.Tensor, num_graphs: int) -> torch.Tensor:
        feat = self.phi(faces)
        if self.readout_type == "sum":
            s = _scatter_sum(feat, face_graph, num_graphs)
            return self.rho(torch.cat((s, torch.log1p(face_counts.to(feat.dtype)).unsqueeze(-1)), dim=-1))

        f_mean = _scatter_mean(feat, face_graph, num_graphs)
        f_max = _scatter_max(feat, face_graph, num_graphs)
        logits = self.att_gate(feat).squeeze(-1)
        # Group-wise softmax via log-sum-exp trick without dynamic Python loops
        max_per_graph = _scatter_max(logits.unsqueeze(-1), face_graph, num_graphs).squeeze(-1)
        weights = torch.exp(logits - max_per_graph[face_graph])
        denom = _scatter_sum(weights.unsqueeze(-1), face_graph, num_graphs).squeeze(-1).clamp_min(1e-12)
        att_weights = (weights / denom[face_graph]).unsqueeze(-1)
        f_att = _scatter_sum(feat * att_weights, face_graph, num_graphs)

        pooled = self.norm(torch.cat((f_mean, f_max, f_att), dim=-1))
        return self.rho(torch.cat((pooled, torch.log1p(face_counts.to(feat.dtype)).unsqueeze(-1)), dim=-1))


class StateSurrogateV1(nn.Module):
    """State-only surrogate over v1 InvariantTwoFaceData (for Phase 0 & Phase 1 baseline)."""

    def __init__(self, hidden_channels: int = 64, mp_layers: int = 4,
                 readout_type: str = "scale_invariant", use_feas_head: bool = True, dropout: float = 0.05):
        super().__init__()
        self.model_config = dict(
            version="v1", hidden_channels=hidden_channels, mp_layers=mp_layers,
            readout_type=readout_type, use_feas_head=use_feas_head, dropout=dropout,
        )
        self.point_in = _mlp(NUM_POINT_FEATURES, hidden_channels, hidden_channels, dropout=dropout)
        self.point_layers = nn.ModuleList(
            _EdgePointLayer(hidden_channels, edge_dim=0, dropout=dropout) for _ in range(mp_layers)
        )
        self.triangle_mlp = _mlp(hidden_channels, hidden_channels, hidden_channels, dropout=dropout)
        self.phi_tri = _mlp(hidden_channels, hidden_channels, hidden_channels, dropout=dropout)
        self.face_mlp = _mlp(2 * hidden_channels + NUM_FACE_FEATURES, hidden_channels, hidden_channels, dropout=dropout)
        self.readout = _ScaleInvariantReadout(hidden_channels, readout_type=readout_type, dropout=dropout)
        self.score_head = _mlp(hidden_channels, hidden_channels, 1, dropout=0.0)
        self.feas_head = _mlp(hidden_channels, hidden_channels, 1, dropout=0.0) if use_feas_head else None

    def encode(self, batch) -> torch.Tensor:
        if hasattr(batch, "point_x_inv"):
            pt_x = batch.point_x_inv
            face_x = batch.face_x_inv
            tri_pts = batch.point_index[batch.triangle_vertices]
        else:
            pt_x = batch.v1_point_x_inv
            face_x = batch.v1_face_x_inv
            tri_pts = batch.triangle_points
        h_pt = self.point_in(pt_x)
        for layer in self.point_layers:
            h_pt = layer(h_pt, batch.point_edge_index, None)
        z = self.triangle_mlp(h_pt[tri_pts].sum(dim=1))

        face_counts = batch.num_faces.reshape(-1).long()
        face_graph = torch.repeat_interleave(torch.arange(batch.num_graphs, device=h_pt.device), face_counts)
        num_faces = face_graph.numel()
        tri_mean = _scatter_mean(self.phi_tri(z), batch.triangle_face, num_faces)
        tri_max = _scatter_max(self.phi_tri(z), batch.triangle_face, num_faces)
        faces = self.face_mlp(torch.cat((tri_mean, tri_max, face_x.to(tri_mean)), dim=-1))
        return self.readout(faces, face_graph, face_counts, batch.num_graphs)

    def forward(self, batch) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        emb = self.encode(batch)
        score = self.score_head(emb).squeeze(-1)
        feas = self.feas_head(emb).squeeze(-1) if self.feas_head is not None else None
        return score, feas, emb


class StateSurrogateV2(nn.Module):
    """Lossless GL(4,Z)-invariant State Surrogate over StateV2Data."""

    def __init__(
        self,
        hidden_channels: int = 64,
        mp_layers: int = 4,
        triangle_layers: int = 2,
        use_edge_circuits: bool = True,
        use_primal_dual: bool = True,
        use_triangle_dual: bool = True,
        readout_type: str = "scale_invariant",
        use_feas_head: bool = True,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.use_edge_circuits = bool(use_edge_circuits)
        self.use_primal_dual = bool(use_primal_dual)
        self.use_triangle_dual = bool(use_triangle_dual)
        self.model_config = dict(
            version="v2",
            hidden_channels=hidden_channels,
            mp_layers=mp_layers,
            triangle_layers=triangle_layers,
            use_edge_circuits=self.use_edge_circuits,
            use_primal_dual=self.use_primal_dual,
            use_triangle_dual=self.use_triangle_dual,
            readout_type=readout_type,
            use_feas_head=use_feas_head,
            dropout=dropout,
        )
        edge_dim = NUM_EDGE_FEATURES_V2 if self.use_edge_circuits else 0
        self.point_in = _mlp(NUM_POINT_FEATURES_V2, hidden_channels, hidden_channels, dropout=dropout)
        self.point_layers = nn.ModuleList(
            _EdgePointLayer(hidden_channels, edge_dim=edge_dim, dropout=dropout) for _ in range(mp_layers)
        )
        if self.use_primal_dual:
            self.facet_in = _mlp(NUM_FACET_FEATURES_V2, hidden_channels, hidden_channels, dropout=dropout)
            self.pd_layers = nn.ModuleList(
                _BipartitePrimalDualLayer(hidden_channels, NUM_PF_EDGE_FEATURES_V2, dropout=dropout)
                for _ in range(2)
            )
            self.pt_pd_merge = _mlp(2 * hidden_channels, hidden_channels, hidden_channels, dropout=dropout)
        else:
            self.facet_in = None
            self.pd_layers = None
            self.pt_pd_merge = None

        self.triangle_mlp = _mlp(hidden_channels, hidden_channels, hidden_channels, dropout=dropout)
        if self.use_triangle_dual:
            self.tri_dual_layers = nn.ModuleList(
                _EdgeTriangleDualLayer(hidden_channels, edge_dim=edge_dim, dropout=dropout)
                for _ in range(triangle_layers)
            )
        else:
            self.tri_dual_layers = None

        self.phi_tri = _mlp(hidden_channels, hidden_channels, hidden_channels, dropout=dropout)
        self.face_mlp = _mlp(2 * hidden_channels + NUM_FACE_FEATURES_V2, hidden_channels, hidden_channels, dropout=dropout)
        self.readout = _ScaleInvariantReadout(hidden_channels, readout_type=readout_type, dropout=dropout)
        self.score_head = _mlp(hidden_channels, hidden_channels, 1, dropout=0.0)
        self.feas_head = _mlp(hidden_channels, hidden_channels, 1, dropout=0.0) if use_feas_head else None

    def encode(self, batch) -> torch.Tensor:
        if getattr(batch, "observation_kind", None) != "two_face_v2":
            raise ValueError("StateSurrogateV2 requires a StateV2Data batch.")
        h_pt = self.point_in(batch.point_x)
        edge_attr = batch.point_edge_attr if self.use_edge_circuits else None
        for layer in self.point_layers:
            h_pt = layer(h_pt, batch.point_edge_index, edge_attr)

        if self.use_primal_dual:
            h_fac = self.facet_in(batch.facet_x)
            h_pt_pd = h_pt
            for pd in self.pd_layers:
                h_pt_pd, h_fac = pd(h_pt_pd, h_fac, batch.pf_edge_index, batch.pf_edge_attr)
            h_pt = h_pt + self.pt_pd_merge(torch.cat((h_pt, h_pt_pd), dim=-1))

        z = self.triangle_mlp(h_pt[batch.triangle_points].sum(dim=1))
        if self.use_triangle_dual:
            dual_attr = batch.triangle_edge_attr if self.use_edge_circuits else None
            for tlayer in self.tri_dual_layers:
                z = tlayer(z, batch.triangle_edge_index, dual_attr)

        face_counts = batch.num_faces.reshape(-1).long()
        face_graph = torch.repeat_interleave(torch.arange(batch.num_graphs, device=h_pt.device), face_counts)
        num_faces = face_graph.numel()
        phi_z = self.phi_tri(z)
        tri_mean = _scatter_mean(phi_z, batch.triangle_face, num_faces)
        tri_max = _scatter_max(phi_z, batch.triangle_face, num_faces)
        faces = self.face_mlp(torch.cat((tri_mean, tri_max, batch.face_x.to(tri_mean)), dim=-1))

        emb = self.readout(faces, face_graph, face_counts, batch.num_graphs)
        if self.use_primal_dual:
            fac_counts = batch.num_facets.reshape(-1).long()
            fac_graph = torch.repeat_interleave(torch.arange(batch.num_graphs, device=h_pt.device), fac_counts)
            emb = emb + 0.25 * _scatter_mean(h_fac, fac_graph, batch.num_graphs)
        return emb

    def forward(self, batch) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        emb = self.encode(batch)
        score = self.score_head(emb).squeeze(-1)
        feas = self.feas_head(emb).squeeze(-1) if self.feas_head is not None else None
        return score, feas, emb


def group_ranking_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    *,
    mode: str = "pairwise_top",
    tau: float = 0.5,
    top_gamma: float = 1.5,
) -> torch.Tensor:
    """Within-polytope ranking loss over a group of feasible states.

    scores: (n,) predicted state scores
    targets: (n,) true utility values for states on the SAME polytope
    """
    n = scores.numel()
    if n < 2:
        return scores.sum() * 0.0
    if mode == "listnet":
        std = targets.std(unbiased=False)
        if std < 1e-5:
            return scores.sum() * 0.0
        scale = std.clamp_min(1e-3)
        shifted = (targets - targets.max()) / scale
        p_true = torch.softmax(shifted / float(tau), dim=0)
        return -(p_true * torch.log_softmax(scores, dim=0)).sum()
    if mode == "pairwise_top":
        std = targets.std(unbiased=False)
        if std < 1e-5:
            return scores.sum() * 0.0
        scale = std.clamp_min(1e-3)
        diff_y = targets.unsqueeze(1) - targets.unsqueeze(0)  # (n, n)
        min_gap = torch.clamp(scale * 1e-4, min=1e-7)
        valid = diff_y > min_gap
        if not valid.any():
            return scores.sum() * 0.0
        if float(top_gamma) == 0.0:
            weights = diff_y.clamp_min(0.0) / scale
        else:
            y_max = targets.max()
            # Top-heavy weight: emphasize pairs where the better item is near the group maximum
            top_weight = torch.exp(float(top_gamma) * ((targets - y_max) / scale).clamp(-6.0, 0.0))
            weights = (diff_y.clamp_min(0.0) / scale) * top_weight.unsqueeze(1)
        diff_s = scores.unsqueeze(1) - scores.unsqueeze(0)
        pair_loss = F.softplus(-diff_s)
        w_valid = weights[valid]
        return (pair_loss[valid] * w_valid).sum() / w_valid.sum().clamp_min(1e-8)
    if mode == "standardized_mse":
        std = targets.std(unbiased=False)
        if std < 1e-6:
            return scores.sum() * 0.0
        norm_y = (targets - targets.mean()) / std
        norm_s = scores - scores.mean()
        return F.mse_loss(norm_s, norm_y)
    if mode == "raw_mse":
        return F.mse_loss(scores, targets)
    raise ValueError(f"Unknown ranking loss mode: {mode!r}")


NUM_TABULAR_FEATURES_V2 = 3 * NUM_POINT_FEATURES_V2 + 3 * NUM_EDGE_FEATURES_V2 + 3 * NUM_FACE_FEATURES_V2 + 2 * NUM_FACET_FEATURES_V2 + 4


def _scatter_std(src: torch.Tensor, index: torch.Tensor, size: int, mean: torch.Tensor) -> torch.Tensor:
    if src.size(0) == 0:
        return src.new_zeros((size, src.size(-1)))
    diff = src - mean[index]
    var = _scatter_mean(diff * diff, index, size)
    return torch.sqrt(var.clamp_min(0.0) + 1e-8)


def extract_tabular_v2_features(batch) -> torch.Tensor:
    """Pool all GL(4,Z)-invariant point, Mori-circuit edge, 2-face, and facet features into a flat vector."""
    n_g = int(batch.num_graphs)
    dev = batch.point_x.device
    g_ids = torch.arange(n_g, device=dev)

    face_counts = batch.num_faces.reshape(-1).long()
    fac_counts = batch.num_facets.reshape(-1).long()
    face_graph = torch.repeat_interleave(g_ids, face_counts)
    fac_graph = torch.repeat_interleave(g_ids, fac_counts)

    if getattr(batch, "num_points_per_graph", None) is not None:
        pt_counts = batch.num_points_per_graph.reshape(-1).long()
        pt_graph = torch.repeat_interleave(g_ids, pt_counts)
    else:
        tri_graph = face_graph[batch.triangle_face]
        pt_graph = torch.zeros(batch.point_x.size(0), dtype=torch.long, device=dev)
        pt_graph[batch.triangle_points] = tri_graph.unsqueeze(-1)
        pt_counts = torch.bincount(pt_graph, minlength=n_g)

    edge_graph = pt_graph[batch.point_edge_index[0]] if batch.point_edge_index.size(1) > 0 else g_ids[:0]
    tri_graph = face_graph[batch.triangle_face]
    tri_counts = torch.bincount(tri_graph, minlength=n_g)

    pt_mean = _scatter_mean(batch.point_x, pt_graph, n_g)
    pt_std = _scatter_std(batch.point_x, pt_graph, n_g, pt_mean)
    pt_max = _scatter_max(batch.point_x, pt_graph, n_g)

    ed_mean = _scatter_mean(batch.point_edge_attr, edge_graph, n_g)
    ed_std = _scatter_std(batch.point_edge_attr, edge_graph, n_g, ed_mean)
    ed_max = _scatter_max(batch.point_edge_attr, edge_graph, n_g)

    fc_mean = _scatter_mean(batch.face_x, face_graph, n_g)
    fc_std = _scatter_std(batch.face_x, face_graph, n_g, fc_mean)
    fc_max = _scatter_max(batch.face_x, face_graph, n_g)

    ft_mean = _scatter_mean(batch.facet_x, fac_graph, n_g)
    ft_max = _scatter_max(batch.facet_x, fac_graph, n_g)

    sizes = torch.stack([
        torch.log1p(pt_counts.to(pt_mean.dtype)),
        torch.log1p(face_counts.to(pt_mean.dtype)),
        torch.log1p(fac_counts.to(pt_mean.dtype)),
        torch.log1p(tri_counts.to(pt_mean.dtype)),
    ], dim=-1)

    return torch.cat([
        pt_mean, pt_std, pt_max,
        ed_mean, ed_std, ed_max,
        fc_mean, fc_std, fc_max,
        ft_mean, ft_max,
        sizes,
    ], dim=-1)


class StateSurrogateTabularMLP(nn.Module):
    """Non-GNN supervised ranker over pooled GL(4,Z)-invariant point, circuit, face, and facet summary statistics."""

    def __init__(
        self,
        hidden_channels: int = 128,
        emb_channels: int = 64,
        num_layers: int = 4,
        use_feas_head: bool = False,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.model_config = dict(
            version="tabular_mlp",
            hidden_channels=hidden_channels,
            emb_channels=emb_channels,
            num_layers=num_layers,
            use_feas_head=use_feas_head,
            dropout=dropout,
        )
        self.in_norm = nn.LayerNorm(NUM_TABULAR_FEATURES_V2)
        self.in_proj = nn.Linear(NUM_TABULAR_FEATURES_V2, hidden_channels)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_channels),
                nn.Linear(hidden_channels, hidden_channels),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, hidden_channels),
            )
            for _ in range(num_layers)
        ])
        self.emb_proj = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, emb_channels),
        )
        self.score_head = _mlp(emb_channels, emb_channels, 1, dropout=0.0)
        self.feas_head = _mlp(emb_channels, emb_channels, 1, dropout=0.0) if use_feas_head else None

    def encode(self, batch) -> torch.Tensor:
        x = extract_tabular_v2_features(batch)
        h = self.in_proj(self.in_norm(x))
        for blk in self.blocks:
            h = h + blk(h)
        return self.emb_proj(h)

    def forward(self, batch) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        emb = self.encode(batch)
        score = self.score_head(emb).squeeze(-1)
        feas = self.feas_head(emb).squeeze(-1) if self.feas_head is not None else None
        return score, feas, emb


def build_surrogate_from_config(config: dict, device: str | torch.device = "cpu") -> nn.Module:
    version = config.get("version", "v2")
    kwargs = {k: v for k, v in config.items() if k != "version"}
    if version == "v1":
        return StateSurrogateV1(**kwargs).to(device)
    if version == "v2":
        return StateSurrogateV2(**kwargs).to(device)
    if version == "v3":
        from models.canonical_cy_pairformer import CanonicalCYPairformer
        return CanonicalCYPairformer(**kwargs).to(device)
    if version == "tabular_mlp":
        return StateSurrogateTabularMLP(**kwargs).to(device)
    raise ValueError(f"Unknown surrogate version: {version!r}")

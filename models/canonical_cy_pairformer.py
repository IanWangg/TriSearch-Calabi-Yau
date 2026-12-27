"""CanonicalCYPairformer (StateSurrogateV3): pure inductive-bias architecture over CanonicalStateData.

Designed from first principles for Calabi-Yau threefold observables across both
cone-scale-dominated objectives (ln V_cup, ln f_min, -N_Mori) and radial-scale-invariant
anisotropic/spectral objectives (Axion WGC):
  1. Zero handcrafted statistical/heuristic features; operates strictly on canonical algebra
     (full pairing matrix P, GLSM subspace projector Pi_Q / Q_basis, weighted 2-simplices T_2
     with Batyrev kappa_{ijk} = l(Theta*), and unsorted signed 4-point Mori circuits C_1).
  2. Simplicial 3-body bilinear contraction mirroring tau_i = 1/2 kappa_{ijk} t^j t^k and
     Jacobian A_{ij} = kappa_{ijk} t^k.
  3. Signed 4-body Mori circuit factor graph mirroring constraint slacks Rt and dual forces R^T y.
  4. Full untruncated Primal-Dual Point <-> Facet cross-attention + bilinear facet-pair coupling.
  5. Exact GLSM gauge-subspace mixing (Pi_Q, spectral norm == 1) + Pair-Biased global attention
     + symmetric M x M pairwise matrix multiplication (Triangular Multiplicative Update) + Pi_Q Z Pi_Q.
  6. Full-rank GLSM-projected differentiable spectral readout (eigvalsh on h x h SPD matrices)
     paired with divisor multi-seed PMA / log-mean-exp extremal pooling and facet readout.
"""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    m = mask.to(x.dtype).unsqueeze(-1)
    denom = m.sum(dim=dim).clamp_min(1.0)
    return (x * m).sum(dim=dim) / denom


def _masked_max(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    neg = torch.finfo(x.dtype).min
    filled = x.masked_fill(~mask.unsqueeze(-1), neg)
    out = filled.max(dim=dim).values
    has_any = mask.any(dim=dim, keepdim=False).unsqueeze(-1)
    return torch.where(has_any, out, torch.zeros_like(out))


def _masked_log_mean_exp(x: torch.Tensor, mask: torch.Tensor, beta: float, dim: int = 1) -> torch.Tensor:
    """Size-invariant smooth extremal pooling: log((1/N) sum exp(beta * x)) / beta."""
    neg = -1e9
    scaled = (x * float(beta)).masked_fill(~mask.unsqueeze(-1), neg)
    lse = torch.logsumexp(scaled, dim=dim)
    cnt = mask.to(x.dtype).sum(dim=dim, keepdim=False).clamp_min(1.0).unsqueeze(-1)
    out = (lse - torch.log(cnt)) / float(beta)
    has_any = mask.any(dim=dim, keepdim=False).unsqueeze(-1)
    return torch.where(has_any, out, torch.zeros_like(out))


def _norm_weighted_pool(x: torch.Tensor, mask: torch.Tensor, dim: int = 1, eps: float = 1e-6) -> torch.Tensor:
    """Scale-invariant perturbation pooling weighted by node L2 norm (zero 1/M dilution)."""
    m = mask.to(x.dtype).unsqueeze(-1)
    w = torch.linalg.vector_norm(x, dim=-1, keepdim=True) * m
    denom = w.sum(dim=dim).clamp_min(eps)
    return (x * w).sum(dim=dim) / denom


def _group_center_nodes(h: torch.Tensor, pt_mask: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
    """Subtract within-group mean node representation for every candidate in a same-polytope group.

    Singleton groups yield identically zero residuals; multi-candidate groups cancel 100% of
    static polytope background at the equivariant node level before pooling.
    """
    bsz = h.size(0)
    if bsz <= 1:
        return torch.zeros_like(h)
    gid = group_ids.to(device=h.device, dtype=torch.long)
    uniq, inv, counts = torch.unique(gid, return_inverse=True, return_counts=True)
    if int(counts.max().item()) <= 1:
        return torch.zeros_like(h)
    n_g = uniq.size(0)
    g_sum = h.new_zeros((n_g, h.size(1), h.size(2)))
    g_sum.index_add_(0, inv, h)
    g_mean = g_sum / counts.to(h.dtype).view(n_g, 1, 1)
    h_tilde = (h - g_mean[inv]) * pt_mask.to(h.dtype).unsqueeze(-1)
    # Explicitly zero singleton groups for exact numerical cleanliness
    singleton = counts[inv] <= 1
    if singleton.any():
        h_tilde = h_tilde.masked_fill(singleton.view(bsz, 1, 1), 0.0)
    return h_tilde


class _CanonicalPairformerBlock(nn.Module):
    """One full Simplicial + Mori Factor + Primal-Dual + GLSM + Pairwise Matrix block."""

    def __init__(self, d_model: int = 64, d_pair: int = 32, num_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = int(d_model)
        self.d_pair = int(d_pair)
        self.num_heads = int(num_heads)
        self.head_dim = d_model // num_heads

        # 1. Simplicial 3-body bilinear contraction (T_2 -> H and T_2 -> Z)
        self.h_norm_tri = _RMSNorm(d_model)
        self.g_norm_tri = _RMSNorm(d_model)
        self.tri_kappa_mlp = _mlp(2, d_model, d_model, dropout=0.0)
        self.tri_fac_proj = nn.Linear(d_model, d_model, bias=False)
        self.tri_bilin = nn.Linear(d_model, d_model, bias=False)
        self.tri_lin = nn.Linear(d_model, d_model, bias=False)
        self.tri_pt_out = _mlp(2 * d_model, d_model, d_model, dropout=dropout)
        self.tri_opp_proj = nn.Linear(d_model, d_model, bias=False)
        self.tri_pair_proj = nn.Linear(d_model, d_pair, bias=False)
        self.ls_tri_h = nn.Parameter(torch.full((d_model,), 0.1))

        # 2. Signed 4-body Mori circuit factor graph (C_1 <-> H and C_1 -> Z)
        self.h_norm_circ = _RMSNorm(d_model)
        self.circ_alpha_mlp = _mlp(4, d_model, d_model, dropout=0.0)
        self.circ_factor_mlp = _mlp(d_model, d_model, d_model, dropout=dropout)
        self.circ_pt_out = _mlp(2 * d_model, d_model, d_model, dropout=dropout)
        self.circ_pair_edge = nn.Linear(d_model, d_pair, bias=False)
        self.circ_pair_opp = nn.Linear(d_model, d_pair, bias=False)
        self.ls_circ_h = nn.Parameter(torch.full((d_model,), 0.1))

        # 3. Full Primal-Dual cross-attention (H <-> G via full P) + facet-mediated pair coupling
        self.h_norm_pd = _RMSNorm(d_model)
        self.g_norm_pd = _RMSNorm(d_model)
        self.p2f_q = nn.Linear(d_model, d_model, bias=False)
        self.p2f_k = nn.Linear(d_model, d_model, bias=False)
        self.p2f_v = nn.Linear(d_model, d_model, bias=False)
        self.p2f_ebias = nn.Linear(d_pair, num_heads, bias=False)
        self.p2f_eval = nn.Linear(d_pair, d_model, bias=False)
        self.p2f_out = nn.Linear(d_model, d_model)
        self.tri_to_fac = nn.Linear(d_model, d_model, bias=False)
        self.ls_pd_g = nn.Parameter(torch.full((d_model,), 0.1))

        self.g_norm_f2p = _RMSNorm(d_model)
        self.f2p_q = nn.Linear(d_model, d_model, bias=False)
        self.f2p_k = nn.Linear(d_model, d_model, bias=False)
        self.f2p_v = nn.Linear(d_model, d_model, bias=False)
        self.f2p_ebias = nn.Linear(d_pair, num_heads, bias=False)
        self.f2p_eval = nn.Linear(d_pair, d_model, bias=False)
        self.f2p_out = nn.Linear(d_model, d_model)
        self.ls_pd_h = nn.Parameter(torch.full((d_model,), 0.1))

        self.pd_pair_g = nn.Linear(d_model, d_pair, bias=False)
        self.pd_pair_e = nn.Linear(d_pair, d_pair, bias=False)
        self.pd_pair_norm = _RMSNorm(d_pair)

        # 4. GLSM subspace mixing (Pi_Q) + Pair-Biased global divisor self-attention + node/facet FFN
        self.h_norm_glsm = _RMSNorm(d_model)
        self.glsm_q_proj = nn.Linear(d_model, d_model, bias=False)
        self.glsm_lin_proj = nn.Linear(d_model, d_model, bias=False)
        self.ls_glsm_h = nn.Parameter(torch.full((d_model,), 0.1))

        self.h_norm_attn = _RMSNorm(d_model)
        self.z_norm_attn = _RMSNorm(d_pair)
        self.sa_q = nn.Linear(d_model, d_model, bias=False)
        self.sa_k = nn.Linear(d_model, d_model, bias=False)
        self.sa_v = nn.Linear(d_model, d_model, bias=False)
        self.sa_zbias = nn.Linear(d_pair, num_heads, bias=False)
        self.sa_zval = nn.Linear(d_pair, d_model, bias=False)
        self.sa_out = nn.Linear(d_model, d_model)
        self.ls_sa_h = nn.Parameter(torch.full((d_model,), 0.1))

        self.h_norm_ffn = _RMSNorm(d_model)
        self.h_ffn = _mlp(d_model, 2 * d_model, d_model, dropout=dropout)
        self.ls_ffn_h = nn.Parameter(torch.full((d_model,), 0.1))

        self.g_norm_ffn = _RMSNorm(d_model)
        self.g_ffn = _mlp(d_model, 2 * d_model, d_model, dropout=dropout)
        self.ls_ffn_g = nn.Parameter(torch.full((d_model,), 0.1))

        # 5. Symmetric M x M pair update (outer product + normalized tri-mult + Pi_Q Z Pi_Q + pair FFN)
        self.h_norm_outprod = _RMSNorm(d_model)
        self.outprod_a = nn.Linear(d_model, d_pair, bias=False)
        self.outprod_b = nn.Linear(d_model, d_pair, bias=False)
        self.z_inj_norm = _RMSNorm(d_pair)
        self.ls_z_inj = nn.Parameter(torch.full((d_pair,), 0.1))

        self.z_norm_mul = _RMSNorm(d_pair)
        self.mul_p1 = nn.Linear(d_pair, d_pair, bias=False)
        self.mul_g1 = nn.Linear(d_pair, d_pair)
        self.mul_p2 = nn.Linear(d_pair, d_pair, bias=False)
        self.mul_g2 = nn.Linear(d_pair, d_pair)
        self.mul_mid_norm = _RMSNorm(d_pair)
        self.mul_out = nn.Linear(d_pair, d_pair)
        self.mul_og = nn.Linear(d_pair, d_pair)
        self.ls_z_mul = nn.Parameter(torch.full((d_pair,), 0.1))

        self.z_norm_pi = _RMSNorm(d_pair)
        self.z_pi_proj = nn.Linear(d_pair, d_pair, bias=False)
        self.ls_z_pi = nn.Parameter(torch.full((d_pair,), 0.1))

        self.z_norm_ffn = _RMSNorm(d_pair)
        self.z_ffn = _mlp(d_pair, 2 * d_pair, d_pair, dropout=dropout)
        self.ls_z_ffn = nn.Parameter(torch.full((d_pair,), 0.1))

    def _simplicial_step(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        batch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, m_max, d = h.shape
        nf_max = g.size(1)
        dh_out = h.new_zeros((bsz, m_max, d))
        dz_tri = h.new_zeros((bsz, m_max, m_max, self.d_pair))
        dg_tri = g.new_zeros((bsz, nf_max, d))

        if batch.tri_points.size(0) == 0:
            return dh_out, dz_tri, dg_tri

        hn = self.h_norm_tri(h)
        gn = self.g_norm_tri(g)
        tb = batch.tri_batch
        tp = batch.tri_points  # (T, 3)
        tf = batch.tri_facets  # (T, 2)
        tk = batch.tri_kappa   # (T,)

        k_feat = torch.stack((torch.log(tk.clamp_min(1.0)), torch.log1p(tk.clamp_min(0.0))), dim=-1)
        u_tri = F.silu(self.tri_kappa_mlp(k_feat) + self.tri_fac_proj(gn[tb, tf[:, 0]] + gn[tb, tf[:, 1]]))  # (T, d)

        ha = hn[tb, tp[:, 0]]
        hb = hn[tb, tp[:, 1]]
        hc = hn[tb, tp[:, 2]]

        ba, bb, bc = self.tri_bilin(ha), self.tri_bilin(hb), self.tri_bilin(hc)
        la, lb, lc = self.tri_lin(ha), self.tri_lin(hb), self.tri_lin(hc)

        # Strictly symmetric in the other two vertices of each triangle
        m_a = u_tri * (bb * bc + lb + lc)
        m_b = u_tri * (ba * bc + la + lc)
        m_c = u_tri * (ba * bb + la + lb)

        flat_idx = torch.cat((tb * m_max + tp[:, 0], tb * m_max + tp[:, 1], tb * m_max + tp[:, 2]), dim=0)
        flat_msg = torch.cat((m_a, m_b, m_c), dim=0)
        total_slots = bsz * m_max
        pt_sum = h.new_zeros((total_slots, d)).index_add(0, flat_idx, flat_msg)
        pt_cnt = h.new_zeros((total_slots, 1)).index_add(0, flat_idx, flat_msg.new_ones((flat_msg.size(0), 1)))
        pt_mean = pt_sum / pt_cnt.clamp_min(1.0)
        dh_out = self.tri_pt_out(torch.cat((pt_sum / 4.0, pt_mean), dim=-1)).view(bsz, m_max, d)

        # Triangle -> Pair (mirrors Jacobian A_{ij} = sum_k kappa_{ijk} t^k)
        oa, ob, oc = self.tri_opp_proj(ha), self.tri_opp_proj(hb), self.tri_opp_proj(hc)
        mp_ab = self.tri_pair_proj(u_tri * oc)
        mp_ac = self.tri_pair_proj(u_tri * ob)
        mp_bc = self.tri_pair_proj(u_tri * oa)
        base = tb * (m_max * m_max)
        i_a, i_b, i_c = tp[:, 0], tp[:, 1], tp[:, 2]
        pair_idx = torch.cat((
            base + i_a * m_max + i_b, base + i_b * m_max + i_a,
            base + i_a * m_max + i_c, base + i_c * m_max + i_a,
            base + i_b * m_max + i_c, base + i_c * m_max + i_b,
        ), dim=0)
        pair_msg = torch.cat((mp_ab, mp_ab, mp_ac, mp_ac, mp_bc, mp_bc), dim=0)
        dz_tri = h.new_zeros((bsz * m_max * m_max, self.d_pair)).index_add(0, pair_idx, pair_msg)
        dz_tri = (dz_tri / 2.0).view(bsz, m_max, m_max, self.d_pair)

        # Triangle -> Facet mean aggregation (couples 2-face triangulations to their 2 containing facets)
        fac_idx = torch.cat((tb * nf_max + tf[:, 0], tb * nf_max + tf[:, 1]), dim=0)
        fac_msg = torch.cat((u_tri, u_tri), dim=0)
        f_slots = bsz * nf_max
        f_sum = g.new_zeros((f_slots, d)).index_add(0, fac_idx, fac_msg)
        f_cnt = g.new_zeros((f_slots, 1)).index_add(0, fac_idx, fac_msg.new_ones((fac_msg.size(0), 1)))
        dg_tri = self.tri_to_fac((f_sum / f_cnt.clamp_min(1.0)).view(bsz, nf_max, d))
        return dh_out, dz_tri, dg_tri

    def _circuit_step(self, h: torch.Tensor, batch) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, m_max, d = h.shape
        dh_out = h.new_zeros((bsz, m_max, d))
        dz_circ = h.new_zeros((bsz, m_max, m_max, self.d_pair))
        if batch.circuit_points.size(0) == 0:
            return dh_out, dz_circ

        hn = self.h_norm_circ(h)
        cb = batch.circuit_batch    # (C,)
        cp = batch.circuit_points   # (C, 4): (a, b, c, d)
        ca = batch.circuit_alpha    # (C, 4): signed (alpha_a, alpha_b, alpha_c, alpha_d)

        roles = ca.new_tensor([0.0, 0.0, 1.0, 1.0]).view(1, 4).expand_as(ca)
        a_feat = torch.stack((
            torch.sign(ca),
            (ca == 0.0).to(ca.dtype),
            torch.sign(ca) * torch.log1p(ca.abs()),
            roles,
        ), dim=-1)  # (C, 4, 4)
        e_r = self.circ_alpha_mlp(a_feat)  # (C, 4, d)
        h_r = hn[cb.unsqueeze(1), cp]      # (C, 4, d)

        # Strictly symmetric in a <-> b and c <-> d
        c_e = self.circ_factor_mlp((e_r * h_r).sum(dim=1))  # (C, d)
        m_r = (e_r * c_e.unsqueeze(1)).reshape(-1, d)       # (4C, d)
        flat_idx = (cb.unsqueeze(1) * m_max + cp).reshape(-1)

        total_slots = bsz * m_max
        pt_sum = h.new_zeros((total_slots, d)).index_add(0, flat_idx, m_r)
        pt_cnt = h.new_zeros((total_slots, 1)).index_add(0, flat_idx, m_r.new_ones((m_r.size(0), 1)))
        pt_mean = pt_sum / pt_cnt.clamp_min(1.0)
        dh_out = self.circ_pt_out(torch.cat((pt_sum / 4.0, pt_mean), dim=-1)).view(bsz, m_max, d)

        # Inject circuit factor into shared-edge pair (a, b) and opposite pair (c, d)
        pe_msg = self.circ_pair_edge(c_e)
        po_msg = self.circ_pair_opp(c_e)
        base = cb * (m_max * m_max)
        ia, ib, ic, id_ = cp[:, 0], cp[:, 1], cp[:, 2], cp[:, 3]
        p_idx = torch.cat((
            base + ia * m_max + ib, base + ib * m_max + ia,
            base + ic * m_max + id_, base + id_ * m_max + ic,
        ), dim=0)
        p_msg = torch.cat((pe_msg, pe_msg, po_msg, po_msg), dim=0)
        dz_circ = h.new_zeros((bsz * m_max * m_max, self.d_pair)).index_add(0, p_idx, p_msg)
        dz_circ = dz_circ.view(bsz, m_max, m_max, self.d_pair)
        return dh_out, dz_circ

    def _primal_dual_step(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        e_pf: torch.Tensor,
        dg_tri: torch.Tensor,
        pt_mask: torch.Tensor,
        fac_mask: torch.Tensor,
        num_facets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, m_max, d = h.shape
        nf_max = g.size(1)
        nh, hd = self.num_heads, self.head_dim

        # Point -> Facet full bipartite cross-attention
        hn = self.h_norm_pd(h)
        gn = self.g_norm_pd(g)
        q_f = self.p2f_q(gn).view(bsz, nf_max, nh, hd)
        k_p = self.p2f_k(hn).view(bsz, m_max, nh, hd)
        v_p = self.p2f_v(hn).view(bsz, m_max, nh, hd)
        eb_p2f = self.p2f_ebias(e_pf)  # (B, M, NF, nh)
        logits_p2f = torch.einsum("bfhd,bmhd->bhfm", q_f, k_p) / math.sqrt(hd) + eb_p2f.permute(0, 3, 2, 1)
        logits_p2f = logits_p2f.masked_fill(~pt_mask[:, None, None, :], -1e9)
        att_p2f = torch.softmax(logits_p2f, dim=-1)
        att_p2f = att_p2f.masked_fill(~fac_mask[:, None, :, None], 0.0)
        ev_p2f = self.p2f_eval(e_pf).view(bsz, m_max, nf_max, nh, hd)
        out_f = (
            torch.einsum("bhfm,bmhd->bfhd", att_p2f, v_p)
            + torch.einsum("bhfm,bmfhd->bfhd", att_p2f, ev_p2f)
        ).reshape(bsz, nf_max, d)
        g_new = g + self.ls_pd_g * (self.p2f_out(out_f) + dg_tri)
        g_new = g_new * fac_mask.to(g.dtype).unsqueeze(-1)

        # Facet -> Point full bipartite cross-attention
        gn2 = self.g_norm_f2p(g_new)
        q_p = self.f2p_q(hn).view(bsz, m_max, nh, hd)
        k_f = self.f2p_k(gn2).view(bsz, nf_max, nh, hd)
        v_f = self.f2p_v(gn2).view(bsz, nf_max, nh, hd)
        eb_f2p = self.f2p_ebias(e_pf)  # (B, M, NF, nh)
        logits_f2p = torch.einsum("bmhd,bfhd->bhmf", q_p, k_f) / math.sqrt(hd) + eb_f2p.permute(0, 3, 1, 2)
        logits_f2p = logits_f2p.masked_fill(~fac_mask[:, None, None, :], -1e9)
        att_f2p = torch.softmax(logits_f2p, dim=-1)
        att_f2p = att_f2p.masked_fill(~pt_mask[:, None, :, None], 0.0)
        ev_f2p = self.f2p_eval(e_pf).view(bsz, m_max, nf_max, nh, hd)
        out_p = (
            torch.einsum("bhmf,bfhd->bmhd", att_f2p, v_f)
            + torch.einsum("bhmf,bmfhd->bmhd", att_f2p, ev_f2p)
        ).reshape(bsz, m_max, d)
        h_new = h + self.ls_pd_h * self.f2p_out(out_p)
        h_new = h_new * pt_mask.to(h.dtype).unsqueeze(-1)

        # Facet-mediated symmetric bilinear point-pair coupling (mirrors Type-2 Mori walls across facets)
        u_pf = F.silu(self.pd_pair_e(e_pf) + self.pd_pair_g(gn2).unsqueeze(1))  # (B, M, NF, d_p)
        u_pf = u_pf * (pt_mask[:, :, None] & fac_mask[:, None, :]).to(u_pf.dtype).unsqueeze(-1)
        nf_scale = torch.sqrt(num_facets.to(u_pf.dtype).clamp_min(1.0)).view(bsz, 1, 1, 1)
        dz_pd = self.pd_pair_norm(torch.einsum("bmfc,bnfc->bmnc", u_pf, u_pf) / nf_scale)
        return h_new, g_new, dz_pd

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        g: torch.Tensor,
        e_pf: torch.Tensor,
        batch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, m_max, d = h.shape
        nh, hd = self.num_heads, self.head_dim
        pt_mask = batch.pt_mask
        fac_mask = batch.fac_mask
        pt_f = pt_mask.to(h.dtype).unsqueeze(-1)
        fac_f = fac_mask.to(g.dtype).unsqueeze(-1)
        pair_mask = pt_mask[:, :, None] & pt_mask[:, None, :]
        pair_f = pair_mask.to(z.dtype).unsqueeze(-1)

        # 1. Simplicial 3-body bilinear contraction
        dh_tri, dz_tri, dg_tri = self._simplicial_step(h, g, batch)
        h = (h + self.ls_tri_h * dh_tri) * pt_f

        # 2. Signed 4-body Mori circuit factor graph
        dh_circ, dz_circ = self._circuit_step(h, batch)
        h = (h + self.ls_circ_h * dh_circ) * pt_f

        # 3. Full Primal-Dual cross-attention + facet-mediated pair coupling
        h, g, dz_pd = self._primal_dual_step(h, g, e_pf, dg_tri, pt_mask, fac_mask, batch.num_facets_per_graph)

        # 4a. Exact GLSM gauge-subspace mixing (Pi_Q and I - Pi_Q)
        hn_q = self.h_norm_glsm(h) * pt_f
        h_pi = torch.bmm(batch.pi_q, hn_q)
        h_lin = hn_q - h_pi
        h = (h + self.ls_glsm_h * (self.glsm_q_proj(h_pi) + self.glsm_lin_proj(h_lin))) * pt_f

        # 4b. Pair-Biased global divisor self-attention
        hn_sa = self.h_norm_attn(h) * pt_f
        zn_sa = self.z_norm_attn(z) * pair_f
        q = self.sa_q(hn_sa).view(bsz, m_max, nh, hd)
        k = self.sa_k(hn_sa).view(bsz, m_max, nh, hd)
        v = self.sa_v(hn_sa).view(bsz, m_max, nh, hd)
        z_bias = self.sa_zbias(zn_sa).permute(0, 3, 1, 2)  # (B, nh, M, M)
        logits = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(hd) + z_bias
        logits = logits.masked_fill(~pt_mask[:, None, None, :], -1e9)
        att = torch.softmax(logits, dim=-1).masked_fill(~pt_mask[:, None, :, None], 0.0)
        z_val = self.sa_zval(zn_sa).view(bsz, m_max, m_max, nh, hd)
        sa_out = (
            torch.einsum("bhij,bjhd->bihd", att, v)
            + torch.einsum("bhij,bijhd->bihd", att, z_val)
        ).reshape(bsz, m_max, d)
        h = (h + self.ls_sa_h * self.sa_out(sa_out)) * pt_f

        # 4c. Node and Facet FFNs
        h = (h + self.ls_ffn_h * self.h_ffn(self.h_norm_ffn(h))) * pt_f
        g = (g + self.ls_ffn_g * self.g_ffn(self.g_norm_ffn(g))) * fac_f

        # 5a. Symmetric pair injection (outer product + triangles + circuits + primal-dual)
        hn_op = self.h_norm_outprod(h) * pt_f
        oa = self.outprod_a(hn_op)
        ob = self.outprod_b(hn_op)
        dz_op = 0.5 * (oa.unsqueeze(2) * ob.unsqueeze(1) + ob.unsqueeze(2) * oa.unsqueeze(1))
        z = (z + self.ls_z_inj * self.z_inj_norm(dz_op + dz_tri + dz_circ + dz_pd)) * pair_f

        # 5b. Normalized symmetric Triangular Multiplicative Update (matrix-product / inversion primitive)
        zn_m = self.z_norm_mul(z) * pair_f
        a_m = torch.sigmoid(self.mul_g1(zn_m)) * self.mul_p1(zn_m) * pair_f
        b_m = torch.sigmoid(self.mul_g2(zn_m)) * self.mul_p2(zn_m) * pair_f
        m_scale = torch.sqrt(batch.num_points_per_graph.to(z.dtype).clamp_min(1.0)).view(bsz, 1, 1, 1)
        m_tri = torch.einsum("bikc,bjkc->bijc", a_m, b_m) / m_scale
        m_tri = 0.5 * (m_tri + m_tri.transpose(1, 2))
        m_out = torch.sigmoid(self.mul_og(zn_m)) * self.mul_out(self.mul_mid_norm(m_tri))
        m_out = 0.5 * (m_out + m_out.transpose(1, 2))
        z = (z + self.ls_z_mul * m_out) * pair_f

        # 5c. GLSM bilinear subspace projection Pi_Q Z Pi_Q
        zn_pi = self.z_norm_pi(z) * pair_f
        z_pi_left = torch.einsum("bia,bajc->bijc", batch.pi_q, zn_pi)
        z_pi = torch.einsum("bijc,bkj->bikc", z_pi_left, batch.pi_q)
        z_pi = 0.5 * (z_pi + z_pi.transpose(1, 2))
        z = (z + self.ls_z_pi * self.z_pi_proj(z_pi)) * pair_f

        # 5d. Symmetric Pair FFN
        z_f = self.z_ffn(self.z_norm_ffn(z))
        z_f = 0.5 * (z_f + z_f.transpose(1, 2))
        z = (z + self.ls_z_ffn * z_f) * pair_f
        return h, z, g


class _GLSMSpectralReadout(nn.Module):
    """Full-rank GLSM-projected differentiable spectral readout over h x h SPD matrices.

    Constructs C symmetric positive-definite matrices S^{(c)} = Q_basis M^{(c)} Q_basis^T
    with M^{(c)} = (1/M) B^{(c)} B^{(c)T} + diag(softplus(d^{(c)}) + eps), guaranteed full
    rank h and strictly invariant to the orthonormal choice of Q_basis.
    """

    NUM_SPEC_STATS = 12

    def __init__(self, d_model: int, d_pair: int, num_channels: int = 6):
        super().__init__()
        self.num_channels = int(num_channels)
        self.out_dim = self.num_channels * self.NUM_SPEC_STATS
        self.z_norm = _RMSNorm(d_pair)
        self.h_norm = _RMSNorm(d_model)
        self.b_proj = nn.Linear(d_pair, self.num_channels)
        self.d_proj = nn.Linear(d_model, self.num_channels)

    @staticmethod
    def _quantiles_sorted(log_ev: torch.Tensor, probs: tuple[float, ...]) -> torch.Tensor:
        # log_ev: (B, C, h), ascending
        h = log_ev.size(-1)
        out = []
        for p in probs:
            pos = p * float(h - 1)
            lo = int(math.floor(pos))
            hi = min(h - 1, lo + 1)
            w = pos - float(lo)
            q = (1.0 - w) * log_ev[..., lo] + w * log_ev[..., hi]
            out.append(q)
        return torch.stack(out, dim=-1)  # (B, C, len(probs))

    def forward(self, h: torch.Tensor, z: torch.Tensor, batch) -> torch.Tensor:
        bsz = h.size(0)
        c = self.num_channels
        pt_mask = batch.pt_mask
        pair_mask = pt_mask[:, :, None] & pt_mask[:, None, :]
        zn = self.z_norm(z) * pair_mask.to(z.dtype).unsqueeze(-1)
        hn = self.h_norm(h) * pt_mask.to(h.dtype).unsqueeze(-1)

        b_all = self.b_proj(zn) * pair_mask.to(z.dtype).unsqueeze(-1)  # (B, M_max, M_max, C)
        d_all = F.softplus(self.d_proj(hn)) + 1e-2                      # (B, M_max, C), >= 0.01

        out = h.new_zeros((bsz, self.out_dim))
        ms_list = batch.num_points_per_graph.tolist()
        hs_list = batch.h_dim_per_graph.tolist()

        # Bucket by (h_dim, num_points) for exact zero-padding batched eigvalsh
        buckets: dict[tuple[int, int], list[int]] = {}
        for idx, (hv, mv) in enumerate(zip(hs_list, ms_list)):
            buckets.setdefault((int(hv), int(mv)), []).append(idx)

        for (hv, mv), indices in buckets.items():
            idx_t = torch.tensor(indices, dtype=torch.long, device=h.device)
            b_sub = b_all[idx_t, :mv, :mv, :].permute(0, 3, 1, 2).float()  # (b, C, m, m)
            d_sub = d_all[idx_t, :mv, :].permute(0, 2, 1).float()          # (b, C, m)
            m_spd = torch.matmul(b_sub, b_sub.transpose(-1, -2)) / float(mv) + torch.diag_embed(d_sub)
            q_sub = batch.q_basis[idx_t, :hv, :mv].unsqueeze(1).float()    # (b, 1, h, m)
            s_c = torch.matmul(torch.matmul(q_sub, m_spd), q_sub.transpose(-1, -2))  # (b, C, h, h)
            s_c = 0.5 * (s_c + s_c.transpose(-1, -2))

            # Small symmetric eigvalsh (h <= 128) is ~10x faster in CPU LAPACK than GPU cuSOLVER
            if s_c.is_cuda and hv <= 128:
                ev = torch.linalg.eigvalsh(s_c.cpu()).to(s_c.device).clamp_min(1e-6)
            else:
                ev = torch.linalg.eigvalsh(s_c).clamp_min(1e-6)  # (b, C, h), ascending
            log_ev = torch.log(ev)
            l_min = log_ev[..., 0]
            l_max = log_ev[..., -1]
            l_mean = log_ev.mean(dim=-1)
            l_std = log_ev.std(dim=-1, unbiased=False)
            cond = l_max - l_min
            gap = (log_ev[..., 1] - l_min) if hv >= 2 else torch.zeros_like(l_min)
            log_h = math.log(float(hv))
            smin = -(torch.logsumexp(-4.0 * log_ev, dim=-1) - log_h) / 4.0
            smax = (torch.logsumexp(4.0 * log_ev, dim=-1) - log_h) / 4.0
            qs = self._quantiles_sorted(log_ev, (0.10, 0.25, 0.50, 0.75)) - l_mean.unsqueeze(-1)  # (b, C, 4)

            feats = torch.cat((
                torch.stack((l_min, l_max, l_mean, l_std, cond, gap, smin - l_mean, smax - l_mean), dim=-1),
                qs,
            ), dim=-1)  # (b, C, 12)
            out[idx_t] = feats.reshape(len(indices), self.out_dim).to(out.dtype)
        return out


class _MultiSeedPMA(nn.Module):
    """Size-invariant multi-seed attention pooling over a variable-size set."""

    def __init__(self, d_model: int, num_seeds: int = 4, num_heads: int = 4, out_bias: bool = True):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_seeds = int(num_seeds)
        self.num_heads = int(num_heads)
        self.head_dim = d_model // num_heads
        self.seeds = nn.Parameter(torch.randn(1, num_seeds, d_model) * 0.02)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(num_seeds * d_model, d_model, bias=out_bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, n, d = x.shape
        nh, hd = self.num_heads, self.head_dim
        q = self.seeds.expand(bsz, -1, -1).view(bsz, self.num_seeds, nh, hd)
        k = self.k_proj(x).view(bsz, n, nh, hd)
        v = self.v_proj(x).view(bsz, n, nh, hd)
        logits = torch.einsum("bshd,bnhd->bhsn", q, k) / math.sqrt(hd)
        logits = logits.masked_fill(~mask[:, None, None, :], -1e9)
        att = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhsn,bnhd->bshd", att, v).reshape(bsz, self.num_seeds * d)
        return self.out_proj(out)


class CanonicalCYPairformer(nn.Module):
    """Pure inductive-bias StateSurrogateV3 over CanonicalStateData."""

    def __init__(
        self,
        hidden_channels: int = 64,
        pair_channels: int = 32,
        num_layers: int = 4,
        num_heads: int = 4,
        spectral_channels: int = 6,
        use_spectral_readout: bool = True,
        use_feas_head: bool = False,
        dropout: float = 0.10,
        use_size_scalars: bool = True,
        use_mori_gram: bool = False,
        use_group_centered_delta: bool = False,
        use_extensive_node_head: bool = False,
    ):
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.pair_channels = int(pair_channels)
        self.num_layers = int(num_layers)
        self.use_spectral_readout = bool(use_spectral_readout)
        self.use_size_scalars = bool(use_size_scalars)
        self.use_mori_gram = bool(use_mori_gram)
        self.use_group_centered_delta = bool(use_group_centered_delta)
        self.use_extensive_node_head = bool(use_extensive_node_head)
        self.model_config = dict(
            version="v3",
            hidden_channels=self.hidden_channels,
            pair_channels=self.pair_channels,
            num_layers=self.num_layers,
            num_heads=int(num_heads),
            spectral_channels=int(spectral_channels),
            use_spectral_readout=self.use_spectral_readout,
            use_feas_head=bool(use_feas_head),
            dropout=float(dropout),
            use_size_scalars=self.use_size_scalars,
            use_mori_gram=self.use_mori_gram,
            use_group_centered_delta=self.use_group_centered_delta,
            use_extensive_node_head=self.use_extensive_node_head,
        )

        d = self.hidden_channels
        dp = self.pair_channels

        # Pure canonical initializations (zero statistical/heuristic features)
        self.h_init = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.h_diag_proj = nn.Linear(1, d)
        self.g_init = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        z_in_dim = 6 if self.use_mori_gram else 4
        self.z_in = _mlp(z_in_dim, dp, dp, dropout=0.0)
        self.pf_in = _mlp(2, dp, dp, dropout=0.0)

        self.blocks = nn.ModuleList([
            _CanonicalPairformerBlock(d_model=d, d_pair=dp, num_heads=num_heads, dropout=dropout)
            for _ in range(self.num_layers)
        ])

        # Branch 1: GLSM full-rank spectral readout
        self.spectral_readout = (
            _GLSMSpectralReadout(d_model=d, d_pair=dp, num_channels=spectral_channels)
            if self.use_spectral_readout else None
        )
        spec_dim = self.spectral_readout.out_dim if self.spectral_readout is not None else 0

        # Branch 2: Divisor directional (RMSNorm) + scale-bearing extremal & multi-seed PMA readout
        self.h_dir_norm = _RMSNorm(d)
        self.pma_dir = _MultiSeedPMA(d, num_seeds=4, num_heads=num_heads)
        self.pma_raw = _MultiSeedPMA(d, num_seeds=4, num_heads=num_heads)
        self.div_proj = _mlp(6 * d, 2 * d, d, dropout=dropout)

        # Branch 3: Facet readout (+ optional legacy dimension scalars; disabled in v3.5)
        self.g_out_norm = _RMSNorm(d)
        self.g_pma = _MultiSeedPMA(d, num_seeds=2, num_heads=num_heads)
        self.fac_proj = _mlp(3 * d, d, d, dropout=dropout)

        size_dim = 4 if self.use_size_scalars else 0
        total_readout_dim = spec_dim + 2 * d + size_dim
        self.readout_norm = nn.LayerNorm(total_readout_dim)
        self.emb_mlp = _mlp(total_readout_dim, 2 * d, d, dropout=dropout)
        self.score_head = _mlp(d, d, 1, dropout=0.0)
        self.feas_head = _mlp(d, d, 1, dropout=0.0) if use_feas_head else None

        # Branch 4 (v3.5): Group-centered node-delta residual readout (eliminates 1/M dilution)
        # Zero-bias linear maps ensure singleton groups (h_tilde == 0) contribute identically 0.0.
        if self.use_group_centered_delta:
            self.pma_delta = _MultiSeedPMA(d, num_seeds=4, num_heads=num_heads, out_bias=False)
            self.delta_proj = nn.Sequential(
                nn.Linear(4 * d, 2 * d, bias=False),
                nn.SiLU(),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(2 * d, d, bias=False),
            )
            self.delta_norm = _RMSNorm(d)
            self.delta_score_head = nn.Sequential(
                nn.Linear(d, d, bias=False),
                nn.SiLU(),
                nn.Linear(d, 1, bias=False),
            )
            self.delta_scale = nn.Parameter(torch.tensor(0.25))
        else:
            self.pma_delta = None
            self.delta_proj = None
            self.delta_norm = None
            self.delta_score_head = None
            self.delta_scale = None

        # Branch 5 (v3_extensive): Pure unary extensive (sum-pooled) canonical divisor potential.
        # Unperturbed vertices cancel identically across siblings (zero 1/M dilution, zero batch dependence).
        if self.use_extensive_node_head:
            self.node_pot_norm = _RMSNorm(d)
            self.node_pot_head = nn.Sequential(
                nn.Linear(d, d),
                nn.SiLU(),
                nn.Linear(d, 1),
            )
            self.extensive_scale = nn.Parameter(torch.tensor(0.25))
        else:
            self.node_pot_norm = None
            self.node_pot_head = None
            self.extensive_scale = None

    def _build_initial_pair_and_pf(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = int(batch.num_graphs)
        m_max = int(batch.max_points)
        pt_mask = batch.pt_mask
        fac_mask = batch.fac_mask
        pair_mask = pt_mask[:, :, None] & pt_mask[:, None, :]

        # Exact initial Jacobian contraction A^{(0)}_{ij} = sum_{k:(i,j,k) in T_2} kappa_{ijk}
        a0 = batch.pi_q.new_zeros((bsz * m_max * m_max,))
        if batch.tri_points.size(0) > 0:
            tb = batch.tri_batch
            tp = batch.tri_points
            tk = batch.tri_kappa
            base = tb * (m_max * m_max)
            ia, ib, ic = tp[:, 0], tp[:, 1], tp[:, 2]
            idx = torch.cat((
                base + ia * m_max + ib, base + ib * m_max + ia,
                base + ia * m_max + ic, base + ic * m_max + ia,
                base + ib * m_max + ic, base + ic * m_max + ib,
            ), dim=0)
            vals = tk.repeat(6)
            a0.index_add_(0, idx, vals)
        a0 = a0.view(bsz, m_max, m_max)
        adj = (a0 > 0.0).to(a0.dtype)
        eye = torch.eye(m_max, device=a0.device, dtype=a0.dtype).unsqueeze(0).expand(bsz, -1, -1)
        if self.use_mori_gram:
            # Exact canonical Mori-cone circuit Gram operator G = R_hat^T R_hat (sign-flip & GL(4,Z) invariant)
            mori_g = batch.pi_q.new_zeros((bsz * m_max * m_max,))
            mori_abs = batch.pi_q.new_zeros((bsz * m_max * m_max,))
            if batch.circuit_points.size(0) > 0:
                cb = batch.circuit_batch
                cp = batch.circuit_points  # (C, 4)
                ca = batch.circuit_alpha   # (C, 4)
                ca_norm = torch.linalg.vector_norm(ca, dim=-1, keepdim=True).clamp_min(1e-8)
                a_hat = ca / ca_norm  # (C, 4)
                outer = a_hat.unsqueeze(2) * a_hat.unsqueeze(1)  # (C, 4, 4)
                base_c = (cb * (m_max * m_max)).view(-1, 1, 1)
                idx_c = (base_c + cp.unsqueeze(2) * m_max + cp.unsqueeze(1)).reshape(-1)
                vals_c = outer.reshape(-1)
                mori_g.index_add_(0, idx_c, vals_c)
                mori_abs.index_add_(0, idx_c, vals_c.abs())
            mori_g = mori_g.view(bsz, m_max, m_max)
            mori_abs = mori_abs.view(bsz, m_max, m_max)
            mori_g_log = torch.sign(mori_g) * torch.log1p(mori_g.abs())
            mori_abs_log = torch.log1p(mori_abs)
            z0_raw = torch.stack((eye, batch.pi_q, torch.log1p(a0), adj, mori_g_log, mori_abs_log), dim=-1)
        else:
            z0_raw = torch.stack((eye, batch.pi_q, torch.log1p(a0), adj), dim=-1)
        z0 = self.z_in(z0_raw) * pair_mask.to(a0.dtype).unsqueeze(-1)

        p = batch.pairings
        pf_raw = torch.stack(((p == -1.0).to(p.dtype), torch.log((p + 2.0).clamp_min(1e-3))), dim=-1)
        pf_mask = (pt_mask[:, :, None] & fac_mask[:, None, :]).to(p.dtype).unsqueeze(-1)
        e_pf = self.pf_in(pf_raw) * pf_mask
        return z0, e_pf

    def encode_backbone(self, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run equivariant Pairformer blocks and unary readout; return (emb_unary, h, z, g)."""
        if getattr(batch, "observation_kind", None) != "canonical_v3":
            raise ValueError("CanonicalCYPairformer requires a CollatedCanonicalBatch.")
        bsz = int(batch.num_graphs)
        m_max = int(batch.max_points)
        nf_max = int(batch.max_facets)
        pt_mask = batch.pt_mask
        fac_mask = batch.fac_mask

        pi_diag = torch.diagonal(batch.pi_q, dim1=1, dim2=2).unsqueeze(-1)  # (B, M, 1)
        h = (self.h_init.expand(bsz, m_max, -1) + self.h_diag_proj(pi_diag)) * pt_mask.to(pi_diag.dtype).unsqueeze(-1)
        g = self.g_init.expand(bsz, nf_max, -1) * fac_mask.to(pi_diag.dtype).unsqueeze(-1)
        z, e_pf = self._build_initial_pair_and_pf(batch)

        for blk in self.blocks:
            h, z, g = blk(h, z, g, e_pf, batch)

        # Branch 1: Spectral GLSM readout
        parts = []
        if self.spectral_readout is not None:
            parts.append(self.spectral_readout(h, z, batch))

        # Branch 2: Divisor directional + scale-sensitive extremal & PMA readout
        h_dir = self.h_dir_norm(h) * pt_mask.to(h.dtype).unsqueeze(-1)
        div_vec = self.div_proj(torch.cat((
            self.pma_dir(h_dir, pt_mask),
            _masked_mean(h_dir, pt_mask),
            _masked_log_mean_exp(h_dir, pt_mask, beta=-4.0),
            _masked_log_mean_exp(h_dir, pt_mask, beta=4.0),
            self.pma_raw(h, pt_mask),
            _masked_mean(h, pt_mask),
        ), dim=-1))
        parts.append(div_vec)

        # Branch 3: Facet readout (+ optional legacy dimension scalars)
        gn = self.g_out_norm(g) * fac_mask.to(g.dtype).unsqueeze(-1)
        fac_vec = self.fac_proj(torch.cat((
            self.g_pma(gn, fac_mask),
            _masked_mean(gn, fac_mask),
            _masked_max(gn, fac_mask),
        ), dim=-1))
        parts.append(fac_vec)

        if self.use_size_scalars:
            sizes = torch.stack((
                torch.log1p(batch.num_points_per_graph.to(h.dtype)),
                torch.log1p(batch.num_facets_per_graph.to(h.dtype)),
                torch.log1p(batch.num_triangles_per_graph.to(h.dtype)),
                torch.log1p(batch.num_circuits_per_graph.to(h.dtype)),
            ), dim=-1)
            parts.append(sizes)

        fused = self.readout_norm(torch.cat(parts, dim=-1))
        emb = self.emb_mlp(fused)
        return emb, h, z, g

    def score_delta_from_nodes(
        self,
        h: torch.Tensor,
        pt_mask: torch.Tensor,
        group_ids: torch.Tensor | None = None,
        ref_mean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute group-centered node-delta residual score (0.0 for singletons or when disabled)."""
        if not self.use_group_centered_delta:
            return h.new_zeros((h.size(0),))
        if ref_mean is not None:
            h_tilde = (h - ref_mean) * pt_mask.to(h.dtype).unsqueeze(-1)
        else:
            if group_ids is None:
                return h.new_zeros((h.size(0),))
            h_tilde = _group_center_nodes(h, pt_mask, group_ids)
        # Scale-invariant perturbation pooling: PMA + norm-weighted + max + min
        p_pma = self.pma_delta(h_tilde, pt_mask)
        p_norm = _norm_weighted_pool(h_tilde, pt_mask)
        p_max = _masked_max(h_tilde, pt_mask)
        p_min = _masked_max(-h_tilde, pt_mask)
        delta_vec = self.delta_proj(torch.cat((p_pma, p_norm, p_max, p_min), dim=-1))
        # Preserve exact 0.0 when delta_vec == 0 (avoid RMSNorm 0/sqrt(eps) scaling noise)
        d_norm = self.delta_norm(delta_vec)
        return self.delta_scale * self.delta_score_head(d_norm).squeeze(-1)

    def score_extensive_from_nodes(self, h: torch.Tensor, pt_mask: torch.Tensor) -> torch.Tensor:
        """Compute pure unary extensive (unnormalized sum) divisor potential (0.0 when disabled)."""
        if not self.use_extensive_node_head:
            return h.new_zeros((h.size(0),))
        phi = self.node_pot_head(self.node_pot_norm(h)).squeeze(-1) * pt_mask.to(h.dtype)
        return (self.extensive_scale / 8.0) * phi.sum(dim=1)

    def encode(self, batch) -> torch.Tensor:
        emb, _, _, _ = self.encode_backbone(batch)
        return emb

    def forward(
        self,
        batch,
        *,
        group_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        emb, h, _, _ = self.encode_backbone(batch)
        score = self.score_head(emb).squeeze(-1)
        if self.use_extensive_node_head:
            score = score + self.score_extensive_from_nodes(h, batch.pt_mask)
        if self.use_group_centered_delta and group_ids is not None:
            score = score + self.score_delta_from_nodes(h, batch.pt_mask, group_ids=group_ids)
        feas = self.feas_head(emb).squeeze(-1) if self.feas_head is not None else None
        return score, feas, emb

"""Zero-shot StateSurrogateV2-guided single-face jump BeFS and cached GA baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from pathlib import Path
from collections.abc import Sequence
import time
from typing import Any

import numpy as np

from eval.algorithm.cyopt_ga import CyoptEncoding, CyoptGAAlgorithm
from eval.algorithm.face_mutation import FaceMutationBeFS
from eval.config import derive_seed
from mdp.cy_state_record import canonical_simplices, two_face_restrictions


def _attach_v1_features(static_inv, graphs: list) -> None:
    """Attach exact StateSurrogateV1 point/face invariant features onto StateV2Data objects."""
    import torch
    m = static_inv.num_points
    pairings = static_inv.pairings
    faces_per_point = np.zeros(m, dtype=np.float32)
    for fpts in static_inv.face_point_indices:
        for p in fpts:
            faces_per_point[p] += 1.0
    pair_cols = [(pairings == v).sum(axis=1).astype(np.float32) for v in (-1, 0, 1, 2)]
    pair_cols.append((pairings >= 3).sum(axis=1).astype(np.float32))
    face_s0 = static_inv.face_static_inv[:, 0]
    face_s1 = static_inv.face_static_inv[:, 1]
    n_faces = static_inv.num_faces
    for g in graphs:
        pe = g.point_edge_index.numpy()
        deg = np.bincount(pe[1], minlength=m).astype(np.float32)
        tris = g.triangle_points.numpy()
        uniq_tris = np.unique(np.sort(tris, axis=1), axis=0)
        tri_cnt = np.bincount(uniq_tris.ravel(), minlength=m).astype(np.float32)
        g.v1_point_x_inv = torch.from_numpy(
            np.stack([faces_per_point, *pair_cols, deg, tri_cnt], axis=1).astype(np.float32)
        )
        t_per_face = np.bincount(g.triangle_face.numpy(), minlength=n_faces).astype(np.float32)
        g.v1_face_x_inv = torch.from_numpy(
            np.stack([face_s0, t_per_face, face_s1], axis=1).astype(np.float32)
        )


class SurrogateScorer:
    """Batch GPU/CPU scorer for a single frozen canonical model (or legacy checkpoint sequence)."""

    def __init__(self, checkpoints: str | Path | Sequence[str | Path], device: str | Any = "cpu"):
        import torch
        from core.canonical_two_face_geometry import CanonicalStateBuilder
        from core.two_face_geometry_v2 import StateV2Builder
        from models.cy_state_surrogate import build_surrogate_from_config

        self.device = torch.device(device)
        self.models = []
        ckpt_list = [checkpoints] if isinstance(checkpoints, (str, Path)) else list(checkpoints)
        if not ckpt_list:
            raise ValueError("SurrogateScorer requires at least one checkpoint.")
        self.checkpoints = [str(Path(p).expanduser().resolve()) for p in ckpt_list]
        for ckpt in self.checkpoints:
            payload = torch.load(ckpt, map_location=self.device, weights_only=False)
            model = build_surrogate_from_config(payload["config"], device=self.device)
            model.load_state_dict(payload["model"])
            model.eval()
            self.models.append(model)
        self._needs_v1 = any(getattr(m, "model_config", {}).get("version") == "v1" for m in self.models)
        versions = {getattr(m, "model_config", {}).get("version", "v2") for m in self.models}
        self._is_v3 = ("v3" in versions)
        if self._is_v3 and versions != {"v3"}:
            raise ValueError(f"Cannot mix v3 canonical checkpoints with other versions: {versions}.")
        self.builder = (
            CanonicalStateBuilder(max_polytopes=64, max_face_entries=100_000)
            if self._is_v3
            else StateV2Builder(max_polytopes=64, max_face_entries=100_000)
        )

    def _score_graphs(
        self,
        graphs: list,
        *,
        parent_graph=None,
        emb_mode: str = "delta",
        return_raw_score: bool = False,
    ):
        """Return (mean_score, std_score, mean_feas_logit_or_None, normalized_emb_or_None[, raw_mean_score])."""
        import torch
        from core.canonical_two_face_geometry import collate_canonical_states
        from core.two_face_geometry_v2 import collate_v2_states

        if not graphs:
            empty = np.empty(0, dtype=np.float64)
            return (empty, empty, None, None, empty, empty) if return_raw_score else (empty, empty, None, None)
        has_parent = (parent_graph is not None) and (emb_mode == "delta")
        all_graphs = [parent_graph, *graphs] if has_parent else graphs
        batch = (
            collate_canonical_states(all_graphs).to(self.device)
            if self._is_v3
            else collate_v2_states(all_graphs).to(self.device)
        )
        same_poly_gids = (
            torch.zeros(len(all_graphs), dtype=torch.long, device=self.device)
            if self._is_v3
            else None
        )
        all_scores, all_raw_unary, all_raw_delta, all_feas, all_embs = [], [], [], [], []
        with torch.no_grad():
            for model in self.models:
                if self._is_v3 and getattr(model, "use_group_centered_delta", False):
                    emb, h, _, _ = model.encode_backbone(batch)
                    sc_unary = model.score_head(emb).squeeze(-1)
                    sc_delta = model.score_delta_from_nodes(h, batch.pt_mask, group_ids=same_poly_gids)
                    sc = sc_unary + sc_delta
                    fe = model.feas_head(emb).squeeze(-1) if model.feas_head is not None else None
                else:
                    sc, fe, emb = model(batch)
                    sc_unary = sc
                    sc_delta = torch.zeros_like(sc)
                if has_parent:
                    sc = sc[1:]
                    sc_unary = sc_unary[1:]
                    sc_delta = sc_delta[1:]
                    fe = fe[1:] if fe is not None else None
                    vec = (emb[1:] - emb[0:1]).double().cpu().numpy()
                    norms = np.linalg.norm(vec, axis=1, keepdims=True)
                    vec = np.where(norms > 1e-12, vec / np.maximum(norms, 1e-12), 0.0)
                    all_embs.append(vec)
                elif emb_mode == "raw":
                    vec = emb.double().cpu().numpy()
                    norms = np.linalg.norm(vec, axis=1, keepdims=True)
                    vec = np.where(norms > 1e-12, vec / np.maximum(norms, 1e-12), 0.0)
                    all_embs.append(vec)
                raw_np = sc.double().cpu().numpy()
                all_raw_unary.append(sc_unary.double().cpu().numpy())
                all_raw_delta.append(sc_delta.double().cpu().numpy())
                # Standardize per-batch child scores before ensembling so additive shifts don't bias std
                sc_np = raw_np.copy()
                if len(sc_np) > 1:
                    sc_std = sc_np.std()
                    if sc_std > 1e-8:
                        sc_np = (sc_np - sc_np.mean()) / sc_std
                    else:
                        sc_np = sc_np - sc_np.mean()
                all_scores.append(sc_np)
                if fe is not None:
                    all_feas.append(fe.double().cpu().numpy())
        stack = np.stack(all_scores, axis=0)
        mean_sc = stack.mean(axis=0)
        std_sc = stack.std(axis=0) if stack.shape[0] > 1 else np.zeros_like(mean_sc)
        raw_unary_mean = np.stack(all_raw_unary, axis=0).mean(axis=0)
        raw_delta_mean = np.stack(all_raw_delta, axis=0).mean(axis=0)
        mean_fe = np.stack(all_feas, axis=0).mean(axis=0) if all_feas else None
        out_emb = None
        if all_embs:
            cat_e = np.concatenate(all_embs, axis=1)
            cat_norms = np.linalg.norm(cat_e, axis=1, keepdims=True)
            out_emb = np.where(cat_norms > 1e-12, cat_e / np.maximum(cat_norms, 1e-12), 0.0)
        if return_raw_score:
            return mean_sc, std_sc, mean_fe, out_emb, raw_unary_mean, raw_delta_mean
        return mean_sc, std_sc, mean_fe, out_emb

    def score_single_face_mutations(
        self,
        configuration,
        parent_restrictions,
        mutations: list[tuple[int, tuple[tuple[int, int, int], ...]]],
        extra_restrictions: list | None = None,
        *,
        return_delta_emb: bool = False,
        emb_mode: str | None = None,
        return_raw_score: bool = False,
    ):
        resolved_mode = emb_mode if emb_mode is not None else ("delta" if return_delta_emb else "none")
        graphs = []
        if mutations:
            graphs.extend(
                self.builder.build_parent_and_children_from_restrictions(
                    configuration, parent_restrictions, mutations
                )
            )
        if extra_restrictions:
            for rest in extra_restrictions:
                graphs.append(self.builder.build_from_restrictions(configuration, rest))
        parent_graph = (
            self.builder.build_from_restrictions(configuration, parent_restrictions)
            if (resolved_mode == "delta" and graphs)
            else None
        )
        if self._needs_v1 and graphs:
            static_inv = self.builder.get_static_from_configuration(configuration)
            _attach_v1_features(static_inv, [parent_graph, *graphs] if parent_graph is not None else graphs)
        if return_raw_score:
            return self._score_graphs(
                graphs, parent_graph=parent_graph, emb_mode=resolved_mode, return_raw_score=True
            )
        mean_sc, std_sc, mean_fe, out_emb = self._score_graphs(
            graphs, parent_graph=parent_graph, emb_mode=resolved_mode
        )
        if return_delta_emb or emb_mode is not None:
            return mean_sc, std_sc, mean_fe, out_emb
        return mean_sc, std_sc, mean_fe


# Backward-compatible alias for archived multi-checkpoint scripts.
SurrogateEnsembleScorer = SurrogateScorer


def solve_plackett_luce_temp(scores: np.ndarray, target_ess: float) -> float:
    """Solve for unique temperature tau > 0 so softmax(scores / tau) has ESS = 1 / sum(p_i^2) = target_ess."""
    n = len(scores)
    if n <= 1 or np.ptp(scores) <= 1e-12:
        return 1.0
    target = float(np.clip(target_ess, 1.0 + 1e-6, n - 1e-6))
    centered = np.asarray(scores, dtype=np.float64) - float(np.max(scores))
    lo, hi = -10.0, 10.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        tau = math.exp(mid)
        w = np.exp(np.clip(centered / tau, -700.0, 0.0))
        p = w / w.sum()
        ess = 1.0 / float(np.dot(p, p))
        if ess < target:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def select_plackett_luce_gumbel(
    scores: np.ndarray,
    m: int,
    ess_mult: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample m items without replacement from ESS-calibrated Plackett-Luce via Gumbel-Top-M."""
    n = len(scores)
    if m >= n:
        return np.lexsort((rng.random(n), -scores))
    if np.ptp(scores) <= 1e-12:
        return rng.choice(n, size=m, replace=False)
    target_ess = min(float(n) - 0.5, max(float(m) + 0.5, float(ess_mult) * float(m)))
    tau = solve_plackett_luce_temp(scores, target_ess)
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
    gumbel = -np.log(-np.log(u))
    keys = (scores - float(np.max(scores))) / tau + gumbel
    chosen = np.argsort(-keys)[:m]
    return chosen[np.argsort(-scores[chosen], kind="mergesort")]


def build_dpp_similarity_kernel(
    delta_emb: np.ndarray,
    sigma: float = 0.7,
    jitter: float = 1e-6,
    *,
    scores: np.ndarray | None = None,
    orth_score: bool = False,
) -> np.ndarray:
    """SPD Gaussian RBF similarity kernel S on L2-normalized parent-child perturbation embeddings.

    When `orth_score=True` and `scores` is provided, projects out the 1D subspace collinear with
    centered quality scores before L2-normalizing so two distinct high-scoring face mutations are
    not penalized merely for both moving along the quality axis.
    """
    psi = np.asarray(delta_emb, dtype=np.float64)
    n = psi.shape[0]
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)
    if orth_score and scores is not None and n >= 3 and np.ptp(scores) > 1e-12:
        s_c = np.asarray(scores, dtype=np.float64) - float(np.mean(scores))
        denom_s = float(np.dot(s_c, s_c))
        if denom_s > 1e-12:
            v_s = (psi.T @ s_c) / denom_s
            psi = psi - np.outer(s_c, v_s)
            norms = np.linalg.norm(psi, axis=1, keepdims=True)
            psi = np.where(norms > 1e-12, psi / np.maximum(norms, 1e-12), 0.0)
    norms_sq = np.sum(psi * psi, axis=1)
    dist_sq = np.maximum(0.0, norms_sq[:, None] + norms_sq[None, :] - 2.0 * (psi @ psi.T))
    denom = max(2.0 * float(sigma) * float(sigma), 1e-8)
    sim = np.exp(-dist_sq / denom)
    sim = (1.0 - jitter) * sim + jitter * np.eye(n, dtype=np.float64)
    np.fill_diagonal(sim, 1.0)
    return sim


def build_face_identity_kernel(
    faces: list[int | None],
    same_face_sim: float = 0.70,
    jitter: float = 1e-6,
) -> np.ndarray:
    """SPD block-constant similarity kernel based purely on discrete 2-face identity (no learned embeddings)."""
    n = len(faces)
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)
    rho = float(np.clip(same_face_sim, 0.0, 1.0 - jitter))
    f_arr = np.array([(-1 - idx) if f is None else int(f) for idx, f in enumerate(faces)], dtype=np.int64)
    same = (f_arr[:, None] == f_arr[None, :]).astype(np.float64)
    sim = rho * same + (1.0 - rho) * np.eye(n, dtype=np.float64)
    np.fill_diagonal(sim, 1.0)
    return sim


def select_dpp_greedy_map(
    scores: np.ndarray,
    sim_kernel: np.ndarray,
    m: int,
    dpp_lambda: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact O(m^2 F) Cholesky greedy MAP inference for sum_{i in Y} s_i + lambda * log det(S_YY)."""
    n = len(scores)
    if m >= n:
        return np.lexsort((rng.random(n), -scores))
    lam = float(dpp_lambda)
    if lam <= 0.0:
        return np.lexsort((rng.random(n), -scores))[:m]
    cis = np.zeros((m, n), dtype=np.float64)
    di2s = np.diag(sim_kernel).copy()
    chosen_mask = np.zeros(n, dtype=bool)
    tie = rng.random(n) * 1e-11
    selected: list[int] = []

    for step in range(m):
        gains = np.where(
            chosen_mask,
            -np.inf,
            scores + lam * np.log(np.maximum(di2s, 1e-15)) + tie,
        )
        best = int(np.argmax(gains))
        selected.append(best)
        chosen_mask[best] = True
        if step + 1 == m:
            break
        di = math.sqrt(max(float(di2s[best]), 1e-15))
        proj = cis[:step, best] @ cis[:step, :] if step > 0 else 0.0
        eis = (sim_kernel[best, :] - proj) / di
        cis[step, :] = eis
        di2s = np.maximum(di2s - eis * eis, 1e-15)

    return np.asarray(selected, dtype=np.int64)


def select_kdpp_exact(
    scores: np.ndarray,
    sim_kernel: np.ndarray,
    m: int,
    ess_mult: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact stochastic k-DPP sampling P(Y) proportional to det(L_Y), L_ij = q_i S_ij q_j."""
    n = len(scores)
    if m >= n:
        return np.lexsort((rng.random(n), -scores))
    target_ess = min(float(n) - 0.5, max(float(m) + 0.5, float(ess_mult) * float(m)))
    tau = solve_plackett_luce_temp(scores, target_ess)
    # q_i^2 = exp((s_i - s_max) / tau) matches Plackett-Luce marginal quality scale when S = I
    log_q = 0.5 * (np.asarray(scores, dtype=np.float64) - float(np.max(scores))) / tau
    q = np.exp(np.clip(log_q, -300.0, 0.0))
    L = (q[:, None] * sim_kernel) * q[None, :]
    L = 0.5 * (L + L.T)

    evals, evecs = np.linalg.eigh(L)
    evals = np.maximum(evals, 1e-15)
    log_mu = np.log(evals)

    # Log-space elementary symmetric polynomials to avoid float overflow/underflow
    log_e = np.full((n + 1, m + 1), -np.inf, dtype=np.float64)
    log_e[:, 0] = 0.0
    for idx in range(1, n + 1):
        k_hi = min(idx, m)
        log_e[idx, 1:k_hi + 1] = np.logaddexp(
            log_e[idx - 1, 1:k_hi + 1],
            log_mu[idx - 1] + log_e[idx - 1, 0:k_hi],
        )

    eig_indices: list[int] = []
    rem = m
    for idx in range(n, 0, -1):
        if rem == 0:
            break
        if idx == rem:
            eig_indices.append(idx - 1)
            rem -= 1
            continue
        log_p = log_mu[idx - 1] + log_e[idx - 1, rem - 1] - log_e[idx, rem]
        if rng.random() < math.exp(float(np.clip(log_p, -700.0, 0.0))):
            eig_indices.append(idx - 1)
            rem -= 1

    V = evecs[:, eig_indices].copy()
    chosen: list[int] = []
    for _ in range(m):
        probs = np.sum(V * V, axis=1)
        if chosen:
            probs[chosen] = 0.0
        total = float(probs.sum())
        if total <= 1e-15:
            remaining = [i for i in np.argsort(-scores) if i not in chosen]
            chosen.extend(remaining[: m - len(chosen)])
            break
        probs = probs / total
        pick = int(rng.choice(n, p=probs))
        chosen.append(pick)
        if V.shape[1] == 1:
            break
        piv = int(np.argmax(np.abs(V[pick, :])))
        piv_val = float(V[pick, piv])
        keep_cols = [c for c in range(V.shape[1]) if c != piv]
        V_next = V[:, keep_cols] - V[:, [piv]] * (V[pick, keep_cols] / piv_val)
        V, _ = np.linalg.qr(V_next, mode="reduced")

    chosen_arr = np.asarray(chosen, dtype=np.int64)
    return chosen_arr[np.argsort(-scores[chosen_arr], kind="mergesort")]


def select_face_stratified(
    scores: np.ndarray,
    faces: list[int | None],
    m: int,
    face_cap: int,
    rng: np.random.Generator,
    crossover_cap: int | None = None,
) -> np.ndarray:
    """Exact Partition-Matroid greedy selection (at most face_cap per 2-face per tier, waterfall fill)."""
    n = len(scores)
    if m >= n:
        return np.lexsort((rng.random(n), -scores))
    cap = max(1, int(face_cap))
    cross_cap = max(1, int(crossover_cap)) if crossover_cap is not None else None
    base_order = np.lexsort((rng.random(n), -scores))
    counts: dict[int, int] = {}
    tiers = np.empty(n, dtype=np.int64)
    next_singleton = -2
    for pos, idx in enumerate(base_order):
        f = faces[int(idx)]
        if f is None:
            if cross_cap is not None:
                fid = -1
                occ = counts.get(fid, 0)
                counts[fid] = occ + 1
                tiers[pos] = occ // cross_cap
                continue
            fid = next_singleton
            next_singleton -= 1
        else:
            fid = int(f)
        occ = counts.get(fid, 0)
        counts[fid] = occ + 1
        tiers[pos] = occ // cap
    strat_order = base_order[np.argsort(tiers, kind="mergesort")]
    return strat_order[:m]


def _draw_multi_face_seed_pool(
    start_dna: tuple[int, ...],
    bounds: list[tuple[int, int]],
    known: set[tuple[int, ...]],
    count: int,
    rng: np.random.Generator,
    k_probs: tuple[tuple[int, float], ...] = ((2, 0.50), (4, 0.30), (0, 0.20)),
) -> list[tuple[int, ...]]:
    """Draw up to `count` distinct multi-face DNAs from `start_dna` (k=0 means global random)."""
    n_faces = len(bounds)
    if n_faces == 0 or count <= 0:
        return []
    ks = [int(k) for k, _ in k_probs]
    probs = np.asarray([float(p) for _, p in k_probs], dtype=np.float64)
    probs = probs / probs.sum()
    local: set[tuple[int, ...]] = set()
    out: list[tuple[int, ...]] = []
    for _ in range(max(100, 12 * count)):
        k = int(rng.choice(ks, p=probs))
        if k <= 0 or k >= n_faces:
            cand = tuple(int(rng.integers(lo, hi + 1)) for lo, hi in bounds)
        else:
            d = list(start_dna)
            chosen_pos = rng.choice(n_faces, size=k, replace=False)
            for pos in chosen_pos:
                lo, hi = bounds[int(pos)]
                entry = int(rng.integers(lo, hi))
                d[int(pos)] = entry + int(entry >= d[int(pos)])
            cand = tuple(d)
        if cand not in known and cand not in local:
            local.add(cand)
            out.append(cand)
            if len(out) >= count:
                break
    return out


def _draw_uniform_single_face_pool(
    parent_dna: tuple[int, ...],
    bounds: list[tuple[int, int]],
    known: set[tuple[int, ...]],
    count: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, tuple[int, ...]]]:
    """Uniformly draw up to `count` unseen single-face mutations (no small-jump bias)."""
    children = []
    local = set()
    for _ in range(50 * count):
        pos = int(rng.integers(len(bounds)))
        lo, hi = bounds[pos]
        entry = int(rng.integers(lo, hi))
        val = entry + int(entry >= parent_dna[pos])
        dna = parent_dna[:pos] + (val,) + parent_dna[pos + 1:]
        if dna not in known and dna not in local:
            local.add(dna)
            children.append((pos, val, dna))
            if len(children) == count:
                return children

    pool = [(p, n) for p, (lo, hi) in enumerate(bounds) for n in range(lo, hi + 1) if n != parent_dna[p]]
    for idx in rng.permutation(len(pool)):
        p, n = pool[int(idx)]
        dna = parent_dna[:p] + (n,) + parent_dna[p + 1:]
        if dna not in known and dna not in local:
            local.add(dna)
            children.append((p, n, dna))
            if len(children) == count:
                break
    return children


@dataclass
class SurrogateFaceBeFS(FaceMutationBeFS):
    name: str = "surrogate_face_befs"
    mutations_per_parent: int = 16
    pool_size: int = 128
    mode: str = "surrogate"                  # "surrogate", "random_pool" or "exact_score"
    selection_rule: str = "top_m"            # Includes dpp and dpp_permuted_scores (same edit kernel).
    ucb_beta: float = 0.5
    rand_safeguard: int = 2
    softmax_temp: float = 0.5
    pl_ess_mult: float = 2.0
    dpp_lambda: float = 1.0
    dpp_sigma: float = 0.7
    dpp_orth_score: bool = False
    face_cap: int = 1
    crossover_fraction: float = 0.0
    crossover_cap: int | None = None
    init_seed_count: int = 0
    init_seed_pool_size: int = 128
    feas_prefilter: bool = False
    online_mode: str = "none"                # "none", "emb", "emb_face", "face"
    online_lam_beta: float = 0.05
    online_lam_w: float = 0.25
    online_lam_b: float = 0.50
    online_min_samples: int = 16
    utility_fn: Any = field(default=None, repr=False)
    scorer: SurrogateEnsembleScorer | None = field(default=None, repr=False)
    candidate_log: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        if self.mode not in ("surrogate", "random_pool", "exact_score"):
            raise ValueError("Unknown face search mode.")
        if self.mode == "exact_score" and (
            self.selection_rule != "face_stratified" or self.face_cap != 1 or self.crossover_fraction
            or self.feas_prefilter or self.scorer is not None
        ):
            raise ValueError("Exact Score requires single-face proposals and one per face per pass without a model.")
        if self.mode == "surrogate" and self.scorer is None:
            raise ValueError("mode='surrogate' requires a SurrogateEnsembleScorer.")

    def exact_expansion(self, event: dict) -> dict:
        """Summarize a measured pool with query indices in queue-admission order."""
        if self.mode != "exact_score":
            raise ValueError("Only Exact Score logs the entire feasible pool.")
        n = event["round_queries"]
        before = event["queries_before"]
        batch = self.candidate_log[-n:] if n else []
        retained = sorted((c["rank"], before + i + 1) for i, c in enumerate(batch)
                          if c["rank"] is not None)
        return dict(parent_dna=event["parent_dna"], proposals=event["pool_size"],
                    feasible=event["pool_size"] - len(event["rejected_candidates"]),
                    before=before, evaluated=n, retained_queries=[q for _, q in retained])

    def run_population(self, context) -> str:
        from eval.rollout import ObjectiveBudgetExhausted

        if not context.remaining_budget:
            return "budget_exhausted"
        if self.mutations_per_parent < 1 or self.pool_size < self.mutations_per_parent or self.encoding is None:
            raise ValueError("Invalid pool_size/mutations_per_parent or missing CyoptEncoding.")
        if not self.encoding.bounds:
            return "dna_space_singleton"

        initial = context.initial
        configuration = initial.state.configuration
        codebook = self.encoding.metadata["face_triangulations"]
        interesting = [f for f, entries in enumerate(codebook) if len(entries) > 1]
        if len(interesting) != len(self.encoding.bounds):
            raise ValueError("Codebook mutable faces do not match DNA bounds.")

        canon_faces = canonical_simplices(configuration.two_face_labels)
        canon_idx = {labels: i for i, labels in enumerate(canon_faces)}
        poly_faces = self.encoding.polytope.faces(2)
        face_labels = [tuple(sorted(int(v) for v in f.labels)) for f in poly_faces]
        pos_to_canon = [canon_idx[face_labels[f]] for f in interesting]
        codebook_canon = [
            tuple(tuple(tuple(int(v) for v in t) for t in entry) for entry in codebook[f])
            for f in interesting
        ]
        # Static canonical restrictions template (for non-interesting faces)
        init_rest = two_face_restrictions(configuration, initial.state.simplices)

        def restrictions_for_dna(dna: tuple[int, ...]) -> tuple:
            out = list(init_rest)
            for pos, entry_idx in enumerate(dna):
                c_idx = pos_to_canon[pos]
                out[c_idx] = (out[c_idx][0], codebook_canon[pos][entry_idx])
            return tuple(out)

        start_dna = tuple(self.encoding.initial_dna[initial.state.key])
        sign = -1.0 if context.goal == "max" else 1.0
        frontier = [(sign * initial.objective, 0, start_dna, initial.state)]
        known = {start_dna}
        sequence = generation = 0
        rng = np.random.default_rng(context.seed)
        # A separate stream keeps proposals and tie breaks paired with the unpermuted run.
        permutation_rng = None
        if self.selection_rule == "dpp_permuted_scores":
            permutation_rng = np.random.default_rng(derive_seed(context.seed, "score_permutation"))

        to_u = self.utility_fn if self.utility_fn is not None else (lambda v: -sign * float(v))
        online_ranker = None
        if self.mode == "surrogate" and self.online_mode != "none":
            from eval.algorithm.online_ranker import PriorAnchorOnlineRanker

            online_ranker = PriorAnchorOnlineRanker(
                mode=self.online_mode,
                lam_beta=self.online_lam_beta,
                lam_w=self.online_lam_w,
                lam_b=self.online_lam_b,
                min_samples=self.online_min_samples,
            )
            _ms0, _ss0, _fe0, init_emb, init_raw_sc, _init_d = self.scorer.score_single_face_mutations(
                configuration, init_rest, [], extra_restrictions=[init_rest],
                emb_mode="raw", return_raw_score=True,
            )
            online_ranker.observe(float(init_raw_sc[0]), init_emb[0], start_dna, float(to_u(initial.objective)))

        try:
            # Optional Step-0 Multi-Face Seeding (shared pool structure for CYJump & Uniform Jump)
            if self.init_seed_count > 0 and self.mode in ("surrogate", "random_pool") and context.remaining_budget:
                seed_dnas = _draw_multi_face_seed_pool(
                    start_dna, self.encoding.bounds, known, self.init_seed_pool_size, rng
                )
                if seed_dnas:
                    seed_rests = [restrictions_for_dna(cdna) for cdna in seed_dnas]
                    t_s0 = time.perf_counter()
                    seed_raw_emb = None
                    seed_raw_sc = None
                    if self.mode == "surrogate":
                        if online_ranker is not None:
                            seed_mean_sc, _sd, _fe, seed_raw_emb, seed_raw_sc, _seed_d = self.scorer.score_single_face_mutations(
                                configuration, init_rest, [], extra_restrictions=seed_rests,
                                emb_mode="raw", return_raw_score=True,
                            )
                        else:
                            seed_mean_sc, _sd, _fe = self.scorer.score_single_face_mutations(
                                configuration, init_rest, [], extra_restrictions=seed_rests,
                            )
                        seed_acq = seed_mean_sc
                    else:
                        seed_acq = rng.random(len(seed_dnas))
                    seed_score_sec = time.perf_counter() - t_s0

                    seed_feas_idx = []
                    seed_cands = {}
                    init_lnV = math.log(initial.objective) if initial.objective > 0 else None
                    with context.generation(
                        generation, parent_dna=list(start_dna), parent_objective=initial.objective,
                        pool_size=len(seed_dnas), score_sec=seed_score_sec,
                    ):
                        if hasattr(context, "prefetch_decode_dnas"):
                            context.prefetch_decode_dnas(self.encoding, seed_dnas)
                        for idx, cdna in enumerate(seed_dnas):
                            known.add(cdna)
                            cand = context.materialize_candidate(self.encoding, cdna)
                            if cand is None:
                                context.reject(cdna, "non_solid_cone")
                                continue
                            seed_feas_idx.append(idx)
                            seed_cands[idx] = cand
                        if seed_feas_idx:
                            sf_arr = np.asarray(seed_feas_idx, dtype=np.int64)
                            m_seed = min(self.init_seed_count, len(sf_arr), context.remaining_budget)
                            if self.mode == "surrogate":
                                order = np.lexsort((rng.random(len(sf_arr)), -seed_acq[sf_arr]))
                                chosen_seed = sf_arr[order[:m_seed]].tolist()
                            else:
                                chosen_rel = rng.choice(len(sf_arr), size=m_seed, replace=False)
                                chosen_seed = sf_arr[chosen_rel].tolist()
                            if len(chosen_seed) > 1 and hasattr(context, "prefetch_candidates"):
                                context.prefetch_candidates([seed_cands[idx] for idx in chosen_seed[:context.remaining_budget]])
                            for rank_i, idx in enumerate(chosen_seed):
                                cdna = seed_dnas[idx]
                                cand = seed_cands[idx]
                                val = context.evaluate_candidate(cand, dna=cdna)
                                if online_ranker is not None:
                                    online_ranker.observe(
                                        float(seed_raw_sc[idx]), seed_raw_emb[idx], cdna, float(to_u(val))
                                    )
                                dlnV = float(math.log(val) - init_lnV) if (val > 0 and init_lnV is not None) else None
                                du = float((val - initial.objective) if context.goal == "max" else (initial.objective - val))
                                self.candidate_log.append({
                                    "algorithm": self.name, "generation_index": generation,
                                    "kind": "seed_multiface", "face": None,
                                    "face_symdiff": sum(
                                        len(set(a[1]) ^ set(b[1])) for a, b in zip(init_rest, seed_rests[idx])
                                    ),
                                    "feasible": True, "objective": float(val), "dlnV": dlnV,
                                    "delta_utility": du, "score": float(seed_acq[idx]), "rank": rank_i,
                                })
                                sequence += 1
                                heapq.heappush(frontier, (sign * val, sequence, cdna, cand))
                                if not context.remaining_budget:
                                    break
                    generation += 1

            while frontier and context.remaining_budget:
                priority, _, parent_dna, parent_state = heapq.heappop(frontier)
                parent_obj = sign * priority
                parent_lnV = math.log(parent_obj) if parent_obj > 0 else None
                parent_rest = two_face_restrictions(configuration, parent_state.simplices)

                n_cross = int(round(self.pool_size * self.crossover_fraction)) if len(frontier) >= 2 else 0
                n_single = self.pool_size - n_cross
                single_draws = _draw_uniform_single_face_pool(parent_dna, self.encoding.bounds, known, n_single, rng)

                # Optional elite crossover with another top-5 frontier member
                cross_draws: list[tuple[tuple[int, ...], tuple]] = []
                if n_cross > 0:
                    top_mates = heapq.nsmallest(min(5, len(frontier)), frontier)
                    local_cross = {d for _, _, d in single_draws}
                    for _ in range(n_cross * 10):
                        if len(cross_draws) >= n_cross:
                            break
                        mate_dna = top_mates[int(rng.integers(len(top_mates)))][2]
                        if mate_dna == parent_dna:
                            continue
                        L = len(parent_dna)
                        cut1 = int(rng.integers(1, L)) if L > 1 else 0
                        child = list(parent_dna)
                        if rng.random() < 0.5:
                            child[cut1:] = mate_dna[cut1:]
                        else:
                            for p in range(L):
                                if rng.random() < 0.5:
                                    child[p] = mate_dna[p]
                        cdna = tuple(child)
                        if cdna not in known and cdna not in local_cross:
                            local_cross.add(cdna)
                            cross_draws.append((cdna, restrictions_for_dna(cdna)))

                if not single_draws and not cross_draws:
                    continue

                # Build pool metadata
                pool_items = []
                single_muts = []
                for pos, val, cdna in single_draws:
                    c_idx = pos_to_canon[pos]
                    new_tris = codebook_canon[pos][val]
                    old_tris = parent_rest[c_idx][1]
                    symdiff = len(set(old_tris) ^ set(new_tris))
                    single_muts.append((c_idx, new_tris))
                    pool_items.append({
                        "kind": "single", "pos": pos, "canon_face": c_idx,
                        "dna": cdna, "symdiff": symdiff,
                    })
                extra_rests = []
                for cdna, crest in cross_draws:
                    symdiff = sum(len(set(a[1]) ^ set(b[1])) for a, b in zip(parent_rest, crest))
                    extra_rests.append(crest)
                    pool_items.append({
                        "kind": "crossover", "pos": None, "canon_face": None,
                        "dna": cdna, "symdiff": symdiff,
                    })

                t_score0 = time.perf_counter()
                delta_emb = None
                raw_emb = None
                raw_mean_sc = None
                if self.mode == "surrogate":
                    if online_ranker is not None:
                        mean_sc, std_sc, mean_fe, raw_emb, raw_mean_sc, raw_delta_sc = self.scorer.score_single_face_mutations(
                            configuration, parent_rest, single_muts,
                            extra_restrictions=extra_rests or None, emb_mode="raw", return_raw_score=True,
                        )
                        if online_ranker.num_observations >= online_ranker.min_samples:
                            online_ranker.fit()
                            acq = online_ranker.predict(
                                raw_mean_sc,
                                raw_emb,
                                [it["dna"] for it in pool_items],
                                delta_scores=raw_delta_sc,
                            )
                        else:
                            acq = mean_sc
                    elif self.selection_rule in ("dpp", "kdpp", "dpp_permuted_scores"):
                        mean_sc, std_sc, mean_fe, delta_emb = self.scorer.score_single_face_mutations(
                            configuration, parent_rest, single_muts,
                            extra_restrictions=extra_rests or None, emb_mode="delta",
                        )
                        acq = mean_sc
                    elif self.selection_rule == "dpp_raw":
                        mean_sc, std_sc, mean_fe, delta_emb = self.scorer.score_single_face_mutations(
                            configuration, parent_rest, single_muts,
                            extra_restrictions=extra_rests or None, emb_mode="raw",
                        )
                        acq = mean_sc
                    else:
                        mean_sc, std_sc, mean_fe = self.scorer.score_single_face_mutations(
                            configuration, parent_rest, single_muts, extra_restrictions=extra_rests or None
                        )
                        if self.selection_rule == "ensemble_ucb":
                            acq = mean_sc + self.ucb_beta * std_sc
                        else:
                            acq = mean_sc
                elif self.mode == "exact_score":
                    # Do not consume proposal RNG for fictitious scores.
                    mean_fe = None
                    acq = np.full(len(pool_items), np.nan)
                else:
                    mean_sc = np.zeros(len(pool_items), dtype=np.float64)
                    std_sc = np.zeros(len(pool_items), dtype=np.float64)
                    mean_fe = None
                    acq = rng.random(len(pool_items))
                score_sec = time.perf_counter() - t_score0

                # Optional pre-decode feasibility filter (only if feas head exists)
                if self.feas_prefilter and mean_fe is not None and len(pool_items) > 2 * self.mutations_per_parent:
                    keep_n = max(2 * self.mutations_per_parent, len(pool_items) // 2)
                    feas_order = np.argsort(-mean_fe)[:keep_n]
                else:
                    feas_order = np.arange(len(pool_items))

                # Materialize (decode) pool candidates: non-solid-cone rejections are free
                feasible_indices = []
                candidates_by_idx = {}
                with context.generation(
                    generation, parent_dna=list(parent_dna), parent_objective=parent_obj,
                    pool_size=len(pool_items), score_sec=score_sec,
                ):
                    if hasattr(context, "prefetch_decode_dnas"):
                        context.prefetch_decode_dnas(
                            self.encoding, [pool_items[int(idx)]["dna"] for idx in feas_order]
                        )
                    for idx in feas_order:
                        item = pool_items[int(idx)]
                        cdna = item["dna"]
                        known.add(cdna)
                        cand = context.materialize_candidate(self.encoding, cdna)
                        if cand is None:
                            context.reject(cdna, "non_solid_cone")
                            self.candidate_log.append({
                                "algorithm": self.name, "generation_index": generation,
                                "kind": item["kind"], "face": item["canon_face"],
                                "face_symdiff": item["symdiff"], "feasible": False,
                                "dlnV": None, "score": float(acq[idx]),
                            })
                            continue
                        feasible_indices.append(int(idx))
                        candidates_by_idx[int(idx)] = cand

                    if not feasible_indices:
                        generation += 1
                        continue

                    f_arr = np.asarray(feasible_indices, dtype=np.int64)
                    f_acq = acq[f_arr]
                    m_keep = min(self.mutations_per_parent, len(f_arr))

                    if self.mode == "exact_score":
                        # Charge in draw order, including edits which will not enter the frontier.
                        chosen_idx = f_arr[:context.remaining_budget].tolist()
                    elif self.mode == "random_pool":
                        if self.selection_rule == "face_stratified":
                            f_faces = [pool_items[int(i)]["canon_face"] for i in f_arr]
                            chosen_rel = select_face_stratified(f_acq, f_faces, m_keep, self.face_cap, rng)
                        else:
                            chosen_rel = rng.choice(len(f_arr), size=m_keep, replace=False)
                        chosen_idx = f_arr[chosen_rel].tolist()
                    elif self.selection_rule in ("top_m", "ensemble_ucb"):
                        order = np.lexsort((rng.random(len(f_arr)), -f_acq))
                        chosen_idx = f_arr[order[:m_keep]].tolist()
                    elif self.selection_rule == "top_m_plus_rand":
                        r_keep = min(self.rand_safeguard, max(0, m_keep - 1))
                        t_keep = m_keep - r_keep
                        order = np.lexsort((rng.random(len(f_arr)), -f_acq))
                        top_part = order[:t_keep]
                        rest_part = order[t_keep:]
                        if r_keep > 0 and len(rest_part) > 0:
                            rand_pick = rng.choice(rest_part, size=min(r_keep, len(rest_part)), replace=False)
                            chosen_rel = np.concatenate([top_part, rand_pick])
                        else:
                            chosen_rel = top_part
                        chosen_idx = f_arr[chosen_rel].tolist()
                    elif self.selection_rule == "softmax":
                        shifted = (f_acq - f_acq.max()) / max(self.softmax_temp, 1e-4)
                        probs = np.exp(shifted)
                        probs = probs / probs.sum()
                        chosen_rel = rng.choice(len(f_arr), size=m_keep, replace=False, p=probs)
                        chosen_idx = f_arr[chosen_rel].tolist()
                    elif self.selection_rule == "plackett_luce":
                        chosen_rel = select_plackett_luce_gumbel(f_acq, m_keep, self.pl_ess_mult, rng)
                        chosen_idx = f_arr[chosen_rel].tolist()
                    elif self.selection_rule in ("dpp", "dpp_raw", "dpp_permuted_scores"):
                        sim_k = build_dpp_similarity_kernel(
                            delta_emb[f_arr], sigma=self.dpp_sigma, scores=f_acq, orth_score=self.dpp_orth_score
                        )
                        if permutation_rng is not None:
                            # Only reassign the feasible scores. Never permute the rows of the kernel.
                            f_acq = permutation_rng.permutation(f_acq)
                            acq[f_arr] = f_acq
                        chosen_rel = select_dpp_greedy_map(f_acq, sim_k, m_keep, self.dpp_lambda, rng)
                        chosen_idx = f_arr[chosen_rel].tolist()
                    elif self.selection_rule == "dpp_face_id":
                        f_faces = [pool_items[int(i)]["canon_face"] for i in f_arr]
                        sim_k = build_face_identity_kernel(f_faces, same_face_sim=self.dpp_sigma)
                        chosen_rel = select_dpp_greedy_map(f_acq, sim_k, m_keep, self.dpp_lambda, rng)
                        chosen_idx = f_arr[chosen_rel].tolist()
                    elif self.selection_rule == "kdpp":
                        sim_k = build_dpp_similarity_kernel(
                            delta_emb[f_arr], sigma=self.dpp_sigma, scores=f_acq, orth_score=self.dpp_orth_score
                        )
                        chosen_rel = select_kdpp_exact(f_acq, sim_k, m_keep, self.pl_ess_mult, rng)
                        chosen_idx = f_arr[chosen_rel].tolist()
                    elif self.selection_rule == "face_stratified":
                        f_faces = [pool_items[int(i)]["canon_face"] for i in f_arr]
                        chosen_rel = select_face_stratified(
                            f_acq, f_faces, m_keep, self.face_cap, rng, crossover_cap=self.crossover_cap
                        )
                        chosen_idx = f_arr[chosen_rel].tolist()
                    else:
                        raise ValueError(f"Unknown selection_rule: {self.selection_rule!r}")

                    measured = []
                    n_eval = min(len(chosen_idx), context.remaining_budget)
                    if n_eval > 1 and hasattr(context, "prefetch_candidates"):
                        context.prefetch_candidates([candidates_by_idx[i] for i in chosen_idx[:n_eval]])
                    for rank_i, idx in enumerate(chosen_idx):
                        item = pool_items[idx]
                        cdna = item["dna"]
                        cand = candidates_by_idx[idx]
                        val = context.evaluate_candidate(cand, dna=cdna)
                        if online_ranker is not None and raw_mean_sc is not None and raw_emb is not None:
                            online_ranker.observe(float(raw_mean_sc[idx]), raw_emb[idx], cdna, float(to_u(val)))
                        if self.mode == "exact_score":
                            # Orient raw utility so higher scores enter the quota first.
                            acq[idx] = -sign * val
                        dlnV = float(math.log(val) - parent_lnV) if (val > 0 and parent_lnV is not None) else None
                        delta_utility = float((val - parent_obj) if context.goal == "max" else (parent_obj - val))
                        self.candidate_log.append({
                            "algorithm": self.name, "generation_index": generation,
                            "kind": item["kind"], "face": item["canon_face"],
                            "face_symdiff": item["symdiff"], "feasible": True,
                            "objective": float(val), "dlnV": dlnV,
                            "delta_utility": delta_utility,
                            "score": float(acq[idx]), "rank": None if self.mode == "exact_score" else rank_i,
                        })
                        measured.append((sign * val, cdna, cand))
                        if not context.remaining_budget:
                            break
                    if self.mode == "exact_score":
                        faces = [pool_items[i]["canon_face"] for i in chosen_idx]
                        retained = select_face_stratified(acq[chosen_idx], faces, m_keep, self.face_cap, rng)
                        for rank, pos in enumerate(retained):
                            self.candidate_log[-len(measured) + int(pos)]["rank"] = rank
                    else:
                        retained = range(len(measured))
                    for pos in retained:
                        key, cdna, cand = measured[pos]
                        sequence += 1
                        heapq.heappush(frontier, (key, sequence, cdna, cand))
                generation += 1
        except ObjectiveBudgetExhausted:
            pass
        return "budget_exhausted" if not context.remaining_budget else "frontier_exhausted"


@dataclass
class CyoptGACachedAlgorithm(CyoptGAAlgorithm):
    """Upstream cyopt.GA with cache_size=100000 so repeated DNAs do not waste unique budget."""

    name: str = field(default="cyopt_ga_cached", init=False)
    cache_size: int = 100000

    def run_population(self, context) -> str:
        from cyopt import GA, TupleSpace
        from eval.rollout import ObjectiveBudgetExhausted

        if context.remaining_budget == 0:
            return "budget_exhausted"
        if self.encoding is None:
            raise RuntimeError("cyopt_ga_cached requires a prepared CyoptEncoding.")
        initial_dna = self.encoding.initial_dna[context.initial.state.key]
        if not self.encoding.bounds:
            return "dna_space_singleton"
        size = 1
        for lo, hi in self.encoding.bounds:
            size *= hi - lo + 1
        effective_elitism = min(self.elitism, size - 1)

        class SeededSpace(TupleSpace):
            first = True

            def random(self, rng):
                if self.first:
                    self.first = False
                    return initial_dna
                return super().random(rng)

        first_fitness = True

        def fitness(dna):
            nonlocal first_fitness
            if first_fitness:
                first_fitness = False
                value = context.initial.objective
            else:
                if context.remaining_budget == 0:
                    raise ObjectiveBudgetExhausted
                candidate = context.materialize_candidate(self.encoding, dna)
                if candidate is None:
                    context.reject(dna, "non_solid_cone")
                    return float("inf")
                value = context.evaluate_candidate(candidate, dna=dna)
            return -value if context.goal == "max" else value

        optimizer = GA(
            fitness_fn=fitness, space=SeededSpace(self.encoding.bounds),
            population_size=self.population_size, mutation_rate=self.mutation_rate,
            elitism=effective_elitism, seed=context.seed, cache_size=self.cache_size,
            selection="tournament", crossover="npoint", mutation_k=1,
        )
        generation, stalled = 0, 0
        try:
            while context.remaining_budget:
                before = context.remaining_budget
                with context.generation(generation, effective_elitism=effective_elitism):
                    optimizer.run(0 if generation == 0 else 1)
                stalled = stalled + 1 if context.remaining_budget == before else 0
                if stalled >= self.max_stalled_generations:
                    return "no_feasible_offspring"
                generation += 1
        except ObjectiveBudgetExhausted:
            pass
        return "budget_exhausted"

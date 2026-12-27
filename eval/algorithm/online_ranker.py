"""Objective-agnostic Prior-Anchored Convex Online Ranking Residual for CYJump.

Adapts a frozen zero-shot surrogate prior on-the-fly during search on a single unseen
polytope using strictly the exact evaluations already collected on that polytope:

    s_t(T) = beta_t * s_0_std(T) + w_t^T phi(T) + sum_f b_{f, dna_f(T)}

fitted by minimizing the scale-invariant Gap-only pairwise ranking loss over observed
(T_k, u_k) pairs with L2 prior anchoring toward (beta=1, w=0, b=0):

    L_GapRank(s_t, u) + 0.5 * lam_beta * (beta - 1)^2 + 0.5 * lam_w * ||w||^2 + 0.5 * lam_b * ||b||^2

Properties:
- 100% objective-agnostic (strictly invariant to positive affine rescaling of u).
- Strictly convex MAP problem solved deterministically via CPU L-BFGS (< 20 ms/update).
- Automatically anchors to the zero-shot prior when data is scarce or prior is already accurate,
  and adapts rapidly when the prior is misaligned on an OOD polytope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _gap_only_pairwise_loss(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Scale-invariant Gap-only pairwise ranking loss (identical to offline top_gamma=0 loss)."""
    n = scores.numel()
    if n < 2:
        return scores.sum() * 0.0
    std = targets.std(unbiased=False)
    if float(std.item()) < 1e-6:
        return scores.sum() * 0.0
    scale = std.clamp_min(1e-4)
    diff_y = targets.unsqueeze(1) - targets.unsqueeze(0)
    min_gap = torch.clamp(scale * 1e-4, min=1e-7)
    valid = diff_y > min_gap
    if not valid.any():
        return scores.sum() * 0.0
    weights = (diff_y.clamp_min(0.0) / scale)[valid]
    diff_s = (scores.unsqueeze(1) - scores.unsqueeze(0))[valid]
    pair_loss = F.softplus(-diff_s)
    return (pair_loss * weights).sum() / weights.sum().clamp_min(1e-8)


@dataclass
class PriorAnchorOnlineRanker:
    """Convex prior-anchored online residual ranker for a single polytope rollout."""

    mode: str = "emb_face"          # "frozen", "emb", "emb_face", "face"
    lam_beta: float = 0.05
    lam_w: float = 0.25
    lam_b: float = 0.50
    min_samples: int = 16
    max_history: int = 512
    lbfgs_steps: int = 25
    emb_center: bool = True

    # Fitted state
    _raw_scores: list[float] = field(default_factory=list, init=False, repr=False)
    _embs: list[np.ndarray] = field(default_factory=list, init=False, repr=False)
    _dnas: list[tuple[int, ...]] = field(default_factory=list, init=False, repr=False)
    _utilities: list[float] = field(default_factory=list, init=False, repr=False)

    beta: float = field(default=1.0, init=False)
    _s_mean: float = field(default=0.0, init=False)
    _s_std: float = field(default=1.0, init=False)
    _e_mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _w: np.ndarray | None = field(default=None, init=False, repr=False)
    _allele_to_idx: dict[tuple[int, int], int] = field(default_factory=dict, init=False, repr=False)
    _b: np.ndarray | None = field(default=None, init=False, repr=False)
    _fitted_n: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.mode not in ("frozen", "emb", "emb_face", "face"):
            raise ValueError(f"Unsupported online ranker mode: {self.mode!r}")

    @property
    def num_observations(self) -> int:
        return len(self._utilities)

    def observe(
        self,
        raw_prior_score: float,
        emb: np.ndarray | None,
        dna: Sequence[int] | None,
        utility: float,
    ) -> None:
        """Record one exact ground-truth evaluation (higher utility is always better)."""
        if not math.isfinite(float(utility)):
            return
        self._raw_scores.append(float(raw_prior_score))
        self._embs.append(
            np.asarray(emb, dtype=np.float32).copy() if emb is not None else np.zeros((0,), dtype=np.float32)
        )
        self._dnas.append(tuple(int(x) for x in dna) if dna is not None else ())
        self._utilities.append(float(utility))

    def observe_batch(
        self,
        raw_prior_scores: Sequence[float],
        embs: np.ndarray | None,
        dnas: Sequence[Sequence[int]] | None,
        utilities: Sequence[float],
    ) -> None:
        n = len(utilities)
        for i in range(n):
            e_i = embs[i] if embs is not None else None
            d_i = dnas[i] if dnas is not None else None
            self.observe(float(raw_prior_scores[i]), e_i, d_i, float(utilities[i]))

    def fit(self) -> dict[str, float]:
        """Refit (beta, w, b) on all observed states via deterministic L-BFGS."""
        n = len(self._utilities)
        if self.mode == "frozen" or n < self.min_samples:
            self.beta = 1.0
            self._w = None
            self._b = None
            self._allele_to_idx = {}
            self._fitted_n = n
            return {"n": float(n), "beta": 1.0, "w_norm": 0.0, "b_norm": 0.0}

        if n > self.max_history:
            sl = slice(n - self.max_history, n)
        else:
            sl = slice(0, n)

        u_np = np.asarray(self._utilities[sl], dtype=np.float32)
        s_np = np.asarray(self._raw_scores[sl], dtype=np.float32)
        if float(u_np.std()) < 1e-7:
            self._fitted_n = n
            return {"n": float(n), "beta": self.beta, "w_norm": 0.0, "b_norm": 0.0}

        s_mean = float(s_np.mean())
        s_std = float(s_np.std())
        if s_std < 1e-6:
            s_std = 1.0
        s_std_np = (s_np - s_mean) / s_std

        use_emb = self.mode in ("emb", "emb_face") and len(self._embs[0]) > 0
        use_face = self.mode in ("face", "emb_face") and len(self._dnas[0]) > 0

        if use_emb:
            e_mat = np.stack(self._embs[sl], axis=0).astype(np.float32)
            if self.emb_center:
                e_mean = e_mat.mean(axis=0, keepdims=True)
                e_mat = e_mat - e_mean
                # Re-normalize row scale stably by mean norm so lam_w is scale-invariant
                rms = float(np.sqrt(np.mean(np.sum(e_mat * e_mat, axis=1))))
                if rms > 1e-6:
                    e_mat = e_mat / rms
                self._e_mean = (e_mean.squeeze(0), rms if rms > 1e-6 else 1.0)
            else:
                self._e_mean = None
            d_emb = e_mat.shape[1]
        else:
            e_mat = None
            self._e_mean = None
            d_emb = 0

        if use_face:
            dnas_sub = self._dnas[sl]
            # Only create parameters for alleles observed at least once
            allele_to_idx: dict[tuple[int, int], int] = {}
            for dna in dnas_sub:
                for pos, val in enumerate(dna):
                    key = (pos, val)
                    if key not in allele_to_idx:
                        allele_to_idx[key] = len(allele_to_idx)
            n_alleles = len(allele_to_idx)
            f_mat = np.zeros((len(dnas_sub), n_alleles), dtype=np.float32)
            inv_sqrt_l = 1.0 / math.sqrt(max(1, len(dnas_sub[0])))
            for row_i, dna in enumerate(dnas_sub):
                for pos, val in enumerate(dna):
                    f_mat[row_i, allele_to_idx[(pos, val)]] = inv_sqrt_l
        else:
            allele_to_idx = {}
            f_mat = None
            n_alleles = 0

        # Build joint convex parameter vector theta = [beta, w (d_emb), b (n_alleles)]
        s_t = torch.from_numpy(s_std_np)
        u_t = torch.from_numpy(u_np)
        e_t = torch.from_numpy(e_mat) if e_mat is not None else None
        f_t = torch.from_numpy(f_mat) if f_mat is not None else None

        beta_p = torch.tensor([1.0], dtype=torch.float32, requires_grad=True)
        params = [beta_p]
        w_p = torch.zeros(d_emb, dtype=torch.float32, requires_grad=True) if use_emb else None
        if w_p is not None:
            params.append(w_p)
        b_p = torch.zeros(n_alleles, dtype=torch.float32, requires_grad=True) if use_face else None
        if b_p is not None:
            params.append(b_p)

        opt = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=self.lbfgs_steps,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        # Normalize L2 penalty inversely with sqrt(n/32) so early steps stay strongly anchored
        # while larger n lets genuine polytope-specific signal dominate smoothly.
        n_scale = math.sqrt(32.0 / max(float(len(u_np)), 1.0))
        lb = float(self.lam_beta) * n_scale
        lw = float(self.lam_w) * n_scale
        lf = float(self.lam_b) * n_scale

        def closure() -> torch.Tensor:
            opt.zero_grad()
            pred = beta_p * s_t
            reg = 0.5 * lb * (beta_p - 1.0).pow(2).sum()
            if w_p is not None and e_t is not None:
                pred = pred + e_t @ w_p
                reg = reg + 0.5 * lw * w_p.pow(2).sum()
            if b_p is not None and f_t is not None:
                pred = pred + f_t @ b_p
                reg = reg + 0.5 * lf * b_p.pow(2).sum()
            loss = _gap_only_pairwise_loss(pred, u_t) + reg
            loss.backward()
            return loss

        opt.step(closure)

        self._s_mean = s_mean
        self._s_std = s_std
        self.beta = float(beta_p.detach().item())
        self._w = w_p.detach().numpy().copy() if w_p is not None else None
        self._b = b_p.detach().numpy().copy() if b_p is not None else None
        self._allele_to_idx = allele_to_idx
        self._fitted_n = n

        return {
            "n": float(n),
            "beta": self.beta,
            "w_norm": float(np.linalg.norm(self._w)) if self._w is not None else 0.0,
            "b_norm": float(np.linalg.norm(self._b)) if self._b is not None else 0.0,
        }

    def predict(
        self,
        raw_prior_scores: Sequence[float],
        embs: np.ndarray | None = None,
        dnas: Sequence[Sequence[int]] | None = None,
        *,
        delta_scores: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Score a candidate batch using the current adapted model.

        When the underlying prior decomposes into a globally consistent unary score `raw_prior_scores`
        plus a zero-mean within-batch residual `delta_scores`, only the unary score is observed across
        generations, while prediction scales both components identically by `beta / s_std`.
        """
        s_np = np.asarray(raw_prior_scores, dtype=np.float64)
        d_np = np.asarray(delta_scores, dtype=np.float64) if delta_scores is not None else None
        if self.mode == "frozen" or self._fitted_n < self.min_samples:
            return (s_np + d_np) if d_np is not None else s_np.copy()

        pred = self.beta * ((s_np - self._s_mean) / self._s_std)
        if d_np is not None:
            pred = pred + self.beta * (d_np / self._s_std)
        if self._w is not None and embs is not None and len(embs) > 0:
            e_np = np.asarray(embs, dtype=np.float64)
            if self._e_mean is not None:
                e_mu, e_rms = self._e_mean
                e_np = (e_np - e_mu[None, :]) / e_rms
            pred = pred + e_np @ self._w.astype(np.float64)
        if self._b is not None and dnas is not None and len(dnas) > 0:
            inv_sqrt_l = 1.0 / math.sqrt(max(1, len(dnas[0])))
            face_bonus = np.zeros(len(dnas), dtype=np.float64)
            a2i = self._allele_to_idx
            b_arr = self._b
            for i, dna in enumerate(dnas):
                acc = 0.0
                for pos, val in enumerate(dna):
                    idx = a2i.get((pos, int(val)))
                    if idx is not None:
                        acc += float(b_arr[idx])
                face_bonus[i] = acc * inv_sqrt_l
            pred = pred + face_bonus
        return pred

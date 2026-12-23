import math
from typing import TYPE_CHECKING, Any

import numpy as np

from core.cy_bounded_cache import BoundedLRU
from reward_functions.common import Reward
from reward_functions.max_lightest_axion_f import _stretched_kcup_tip

if TYPE_CHECKING:
    from mdp.cy_triangulation_state import CYTriangulationState
else:
    CYTriangulationState = Any


def _dominant_instanton_basis(cy, tip) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select h11 linearly independent prime toric divisor charges sorted by increasing volume.

    Returns (Q_mat, basis_tau, Q_all, tau_all).
    """
    h11 = int(cy.h11())
    tau = np.asarray(cy.compute_divisor_volumes(tip, in_basis=False), dtype=np.float64)
    glsm = np.asarray(cy.glsm_charge_matrix(include_origin=False), dtype=np.float64)
    Q_all = glsm.T  # (n_div, h11)

    order = np.argsort(tau, kind="mergesort")
    Q_orth = np.empty((h11, 0), dtype=np.float64)
    basis_q = []
    basis_tau = []
    for idx in order:
        cand = Q_all[int(idx)]
        cand_norm = float(np.linalg.norm(cand))
        if cand_norm <= 1e-12:
            continue
        if Q_orth.shape[1] == 0:
            Q_orth = (cand / cand_norm)[:, None]
            basis_q.append(cand)
            basis_tau.append(float(tau[int(idx)]))
        else:
            rem = cand.copy()
            for _ in range(2):
                rem = rem - Q_orth @ (Q_orth.T @ rem)
            rn = float(np.linalg.norm(rem))
            if rn > 1e-8 * max(1.0, cand_norm):
                Q_orth = np.column_stack([Q_orth, rem / rn])
                basis_q.append(cand)
                basis_tau.append(float(tau[int(idx)]))
        if len(basis_q) == h11:
            break

    if len(basis_q) != h11:
        raise ValueError(
            f"Could not find {h11} linearly independent divisor charges (found {len(basis_q)})."
        )

    Q_mat = np.vstack(basis_q)
    basis_tau_arr = np.asarray(basis_tau, dtype=np.float64)
    return Q_mat, basis_tau_arr, Q_all, tau


def _sym_inverse_kahler_metric(cy, tip) -> np.ndarray:
    Kinv = np.asarray(cy.compute_inverse_kahler_metric(tip), dtype=np.float64)
    return 0.5 * (Kinv + Kinv.T)


def lightest_axion_log_wgc_product(cy, tip) -> float:
    """Compute ln(f_lightest * S_lightest / M_pl) at `tip` using the dominant instanton basis."""
    Q_mat, basis_tau, _, _ = _dominant_instanton_basis(cy, tip)
    tau_b = float(basis_tau[-1])
    if not math.isfinite(tau_b) or tau_b <= 0.0:
        raise ValueError(f"Invalid lightest-axion divisor volume tau_b = {tau_b}.")

    h11 = Q_mat.shape[0]
    rhs = np.zeros(h11, dtype=np.float64)
    rhs[-1] = 1.0
    v = np.linalg.solve(Q_mat, rhs)

    Kinv = _sym_inverse_kahler_metric(cy, tip)
    try:
        w = np.linalg.solve(Kinv, v)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(Kinv, v, rcond=None)[0]

    quad = float(v @ w)
    if not math.isfinite(quad) or quad <= 0.0:
        raise ValueError(f"Invalid axion kinetic quadratic form v^T K v = {quad}.")
    # ln(f / M_pl) + ln(2 * pi * tau_b) = 0.5 * ln(v^T K v) + ln(sqrt(2) * tau_b)
    return float(0.5 * math.log(quad) + math.log(math.sqrt(2.0) * tau_b))


def max_basis_axion_log_wgc_product(cy, tip) -> float:
    """Compute max_{a=1..h11} ln(f_a * S_a / M_pl) across the dominant instanton basis at `tip`."""
    Q_mat, basis_tau, _, _ = _dominant_instanton_basis(cy, tip)
    if not np.all(np.isfinite(basis_tau)) or np.any(basis_tau <= 0.0):
        raise ValueError("Non-positive or non-finite divisor volume in dominant instanton basis.")

    V = np.linalg.inv(Q_mat)  # columns are v_a = Q_mat^{-1} e_a
    Kinv = _sym_inverse_kahler_metric(cy, tip)
    try:
        W = np.linalg.solve(Kinv, V)
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(Kinv, V, rcond=None)[0]

    quads = np.sum(V * W, axis=0)
    if not np.all(np.isfinite(quads)) or np.any(quads <= 0.0):
        raise ValueError(f"Invalid axion kinetic quadratic forms min={float(np.min(quads))}.")
    ln_sf = 0.5 * np.log(quads) + np.log(math.sqrt(2.0) * basis_tau)
    return float(np.max(ln_sf))


def spectral_axion_log_wgc_bound(cy, tip) -> float:
    """Compute basis-free multi-axion spectral WGC bound -0.5 * ln(lambda_min(Z Z^T)).

    With canonically normalized instanton vectors z_I = (1 / (sqrt(2) * tau_I)) K^{-1/2} q_I
    for all prime toric divisors I = 1..M, sigma_min(Z) bounds the multi-axion WGC convex hull
    inradius r_in via sigma_min(Z) / sqrt(M) <= r_in <= sigma_min(Z), reduces exactly to
    ln(f * S / M_pl) for h11 = 1, and is strictly invariant under both radial rescaling
    t -> lambda * t and divisor basis changes B in GL(h11, Z).
    """
    tau = np.asarray(cy.compute_divisor_volumes(tip, in_basis=False), dtype=np.float64)
    if not np.all(np.isfinite(tau)) or np.any(tau <= 0.0):
        raise ValueError("Non-positive or non-finite prime toric divisor volume for spectral WGC.")
    Q_all = np.asarray(cy.glsm_charge_matrix(include_origin=False), dtype=np.float64).T  # (M, h11)
    Kinv = _sym_inverse_kahler_metric(cy, tip)

    evals_k, evecs_k = np.linalg.eigh(Kinv)
    if not np.all(np.isfinite(evals_k)) or float(evals_k[0]) <= 0.0:
        raise ValueError(f"Inverse Kahler metric is not positive definite: min_eig={float(evals_k[0])}.")
    # K^{-1/2} Q_all^T diag(1 / (2 * tau^2)) Q_all K^{-1/2}
    scaled_Q = Q_all / (math.sqrt(2.0) * tau[:, None])  # (M, h11)
    proj = scaled_Q @ evecs_k  # (M, h11)
    Z_T = proj * np.sqrt(evals_k)[None, :]  # (M, h11), columns are z_I in eigenbasis of K^{-1}
    gram = Z_T.T @ Z_T  # (h11, h11) symmetric PSD
    gram = 0.5 * (gram + gram.T)
    evals_g = np.linalg.eigvalsh(gram)
    lam_min = float(evals_g[0])
    if not math.isfinite(lam_min) or lam_min <= 0.0:
        raise ValueError(f"Degenerate spectral WGC Gram matrix: lam_min={lam_min}.")
    return float(-0.5 * math.log(lam_min))


class _BaseAxionWGCReward(Reward):
    """Shared stretched-Kcup-tip cached reward base for 2-face-lossless Axion WGC objectives."""

    reward_name: str = ""

    def __init__(self) -> None:
        self._objective_by_state_key = BoundedLRU(max_bytes=16 * 1024**2, max_entries=8192)

    def _compute(self, cy, tip) -> float:
        raise NotImplementedError

    def metric(self, state: CYTriangulationState) -> float:
        provider = getattr(state, "objective_value", None)
        if callable(provider):
            return float(provider(self.reward_name))
        state_key = str(state.key)
        cached = self._objective_by_state_key.get(state_key)
        if cached is not None:
            return cached

        triangulation = getattr(state, "cy_triangulation", None)
        if triangulation is None:
            raise ValueError(f"{self.reward_name} requires a materialized CYTools triangulation.")

        cy = triangulation.get_cy()
        dimension = int(cy.dimension())
        if dimension != 3:
            raise ValueError(
                f"{self.reward_name} requires a Calabi-Yau threefold, "
                f"but CYTools returned dimension {dimension}."
            )

        tip = _stretched_kcup_tip(cy, state_key)
        value = self._compute(cy, tip)
        if not math.isfinite(value):
            raise ValueError(
                f"{self.reward_name} returned nonfinite value {value} for state '{state_key}'."
            )
        self._objective_by_state_key[state_key] = value
        return value

    def __call__(
        self,
        state: CYTriangulationState,
        next_state: CYTriangulationState,
    ) -> float:
        return self.from_objectives(self.metric(state), self.metric(next_state))

    def from_objectives(self, current: float, following: float) -> float:
        return float(following - current)


class MaxLightestAxionWGCReward(_BaseAxionWGCReward):
    """Maximize ln(f_lightest * S_lightest / M_pl) at the stretched Kcup tip."""

    reward_name = "max_lightest_axion_wgc"

    def _compute(self, cy, tip) -> float:
        return lightest_axion_log_wgc_product(cy, tip)


class MaxWGCMaxSFReward(_BaseAxionWGCReward):
    """Maximize max_{a=1..h11} ln(f_a * S_a / M_pl) across the dominant instanton basis."""

    reward_name = "max_wgc_max_sf"

    def _compute(self, cy, tip) -> float:
        return max_basis_axion_log_wgc_product(cy, tip)


class MaxWGCSpectralReward(_BaseAxionWGCReward):
    """Maximize basis-free multi-axion spectral WGC bound -ln(sigma_min(Z))."""

    reward_name = "max_wgc_spectral"

    def _compute(self, cy, tip) -> float:
        return spectral_axion_log_wgc_bound(cy, tip)

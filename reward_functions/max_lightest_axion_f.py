import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from core.cy_bounded_cache import BoundedLRU
from reward_functions.common import Reward
from reward_functions.max_kcup import _solve_highs_min_norm_qp

if TYPE_CHECKING:
    from mdp.cy_triangulation_state import CYTriangulationState
else:
    CYTriangulationState = Any


def _stretched_kcup_tip(cy, state_key: str) -> np.ndarray:
    """Solve for the stretched Kcup cone tip (c=1) using the robust MOSEK/OSQP/CVXOPT chain."""
    from core.fast_mori_cap import fast_mori_cone_cap_in_basis

    kcup = fast_mori_cone_cap_in_basis(cy).dual()
    tip = kcup.tip_of_stretched_cone(c=1, backend="mosek")
    if tip is None or not np.isfinite(tip).all():
        warnings.warn(
            f"max_lightest_axion_f mosek tip solver failed for state '{state_key}'; retrying with qpsolvers highs QP.",
            RuntimeWarning,
        )
        tip = _solve_highs_min_norm_qp(kcup, c=1.0, constraint_error_tol=0.05)
    if tip is None or not np.isfinite(tip).all():
        warnings.warn(
            f"max_lightest_axion_f highs tip solver failed for state '{state_key}'; retrying with rescaled mosek.",
            RuntimeWarning,
        )
        for power in (4, 8, 12, 16, 20):
            scale = 2.0 ** -power
            scaled = kcup.tip_of_stretched_cone(
                c=scale, backend="mosek", constraint_error_tol=0.05 * scale,
            )
            if scaled is not None and np.isfinite(scaled).all():
                candidate = np.asarray(scaled, dtype=np.float64) / scale
                if np.isfinite(candidate).all():
                    tip = candidate
                    break
    if tip is None or not np.isfinite(tip).all():
        warnings.warn(
            f"max_lightest_axion_f tip solver failed for state '{state_key}'; retrying with osqp.",
            RuntimeWarning,
        )
        tip = kcup.tip_of_stretched_cone(c=1, backend="osqp")
    if tip is None or not np.isfinite(tip).all():
        warnings.warn(
            f"max_lightest_axion_f tip solver failed for state '{state_key}'; retrying with cvxopt.",
            RuntimeWarning,
        )
        tip = kcup.tip_of_stretched_cone(c=1, backend="cvxopt")
    if tip is None or not np.isfinite(tip).all():
        raise ValueError(
            f"max_lightest_axion_f could not solve the stretched cone tip for state '{state_key}'."
        )
    return np.asarray(tip, dtype=np.float64)


def lightest_axion_log_decay_constant(cy, tip) -> float:
    """Compute ln(f_lightest / M_pl) at `tip` following CYOpt (arXiv:2405.08871, Eq. 4.8)."""
    h11 = int(cy.h11())
    tau = np.asarray(cy.compute_divisor_volumes(tip, in_basis=False), dtype=np.float64)
    glsm = np.asarray(cy.glsm_charge_matrix(include_origin=False), dtype=np.float64)
    Q_all = glsm.T  # (n_div, h11)

    order = np.argsort(tau, kind="mergesort")
    Q_orth = np.empty((h11, 0), dtype=np.float64)
    basis_q = []
    for idx in order:
        cand = Q_all[int(idx)]
        cand_norm = float(np.linalg.norm(cand))
        if cand_norm <= 1e-12:
            continue
        if Q_orth.shape[1] == 0:
            Q_orth = (cand / cand_norm)[:, None]
            basis_q.append(cand)
        else:
            rem = cand.copy()
            for _ in range(2):
                rem = rem - Q_orth @ (Q_orth.T @ rem)
            rn = float(np.linalg.norm(rem))
            if rn > 1e-8 * max(1.0, cand_norm):
                Q_orth = np.column_stack([Q_orth, rem / rn])
                basis_q.append(cand)
        if len(basis_q) == h11:
            break

    if len(basis_q) != h11:
        raise ValueError(
            f"Could not find {h11} linearly independent divisor charges (found {len(basis_q)})."
        )

    Q_mat = np.vstack(basis_q)  # (h11, h11); row h11-1 is Q_b for the lightest axion
    rhs = np.zeros(h11, dtype=np.float64)
    rhs[-1] = 1.0
    v = np.linalg.solve(Q_mat, rhs)

    Kinv = np.asarray(cy.compute_inverse_kahler_metric(tip), dtype=np.float64)
    Kinv = 0.5 * (Kinv + Kinv.T)
    try:
        w = np.linalg.solve(Kinv, v)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(Kinv, v, rcond=None)[0]

    quad = float(v @ w)
    if not math.isfinite(quad) or quad <= 0.0:
        raise ValueError(f"Invalid axion kinetic quadratic form v^T K v = {quad}.")
    return float(0.5 * math.log(quad) - math.log(math.sqrt(2.0) * math.pi))


class MaxLightestAxionFReward(Reward):
    """Maximize ln(f_lightest / M_pl) for the lightest C4 axion at the stretched Kcup tip."""

    reward_name = "max_lightest_axion_f"

    def __init__(self) -> None:
        self._objective_by_state_key = BoundedLRU(max_bytes=16 * 1024**2, max_entries=8192)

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
            raise ValueError("max_lightest_axion_f requires a materialized CYTools triangulation.")

        cy = triangulation.get_cy()
        dimension = int(cy.dimension())
        if dimension != 3:
            raise ValueError(
                "max_lightest_axion_f requires a Calabi-Yau threefold, "
                f"but CYTools returned dimension {dimension}."
            )

        tip = _stretched_kcup_tip(cy, state_key)
        value = lightest_axion_log_decay_constant(cy, tip)
        if not math.isfinite(value):
            raise ValueError(
                f"max_lightest_axion_f returned nonfinite value {value} for state '{state_key}'."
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

import math
import warnings
from typing import TYPE_CHECKING, Any, Dict

import numpy as np
import qpsolvers
from scipy import sparse

from reward_functions.common import Reward
from core.cy_bounded_cache import BoundedLRU


def _solve_highs_min_norm_qp(kcup, c: float = 1.0, constraint_error_tol: float = 0.05) -> np.ndarray | None:
    """Solve the exact same L2 minimum-norm QP (min ||t||^2 s.t. H t >= c) via HiGHS."""
    if not hasattr(kcup, "hyperplanes"):
        return None
    hp = np.asarray(kcup.hyperplanes(), dtype=np.float64)
    if hp.size == 0:
        return None
    n = hp.shape[1]
    P = 2.0 * sparse.identity(n, dtype=np.float64, format="csc")
    q = np.zeros(n, dtype=np.float64)
    G = -sparse.csc_matrix(hp, dtype=np.float64)
    for power in (0, 6, 12):
        scale = float(c) * (2.0 ** -power)
        h = np.full(hp.shape[0], -scale, dtype=np.float64)
        try:
            sol = qpsolvers.solve_qp(P, q, G, h, solver="highs", time_limit=30.0)
        except Exception:
            sol = None
        if sol is None or not np.isfinite(sol).all():
            continue
        tip = np.asarray(sol, dtype=np.float64) / (2.0 ** -power)
        if not np.isfinite(tip).all():
            continue
        max_viol = float(np.max(G.dot(tip)) + c)
        if max_viol <= constraint_error_tol:
            return tip
    return None

if TYPE_CHECKING:
    from mdp.cy_triangulation_state import CYTriangulationState
else:
    CYTriangulationState = Any


class MaxKcupReward(Reward):
    """Maximize log CY volume at the stretched Kcup cone tip."""

    reward_name = "max_kcup"

    def __init__(self) -> None:
        self._volume_by_state_key = BoundedLRU(max_bytes=16 * 1024**2, max_entries=8192)

    def metric(self, state: CYTriangulationState) -> float:
        provider = getattr(state, "objective_value", None)
        if callable(provider):
            return float(provider(self.reward_name))
        state_key = str(state.key)
        cached_volume = self._volume_by_state_key.get(state_key)
        if cached_volume is not None:
            return cached_volume

        triangulation = getattr(state, "cy_triangulation", None)
        if triangulation is None:
            raise ValueError("max_kcup requires a materialized CYTools triangulation.")

        cy = triangulation.get_cy()
        dimension = int(cy.dimension())
        if dimension != 3:
            raise ValueError(
                "max_kcup requires a Calabi-Yau threefold, "
                f"but CYTools returned dimension {dimension}."
            )

        from core.fast_mori_cap import fast_mori_cone_cap_in_basis

        kcup = fast_mori_cone_cap_in_basis(cy).dual()
        tip = kcup.tip_of_stretched_cone(c=1, backend="mosek")
        if tip is None or not np.isfinite(tip).all():
            warnings.warn(
                f"max_kcup mosek tip solver failed for state '{state_key}'; retrying with qpsolvers highs QP.",
                RuntimeWarning,
            )
            tip = _solve_highs_min_norm_qp(kcup, c=1.0, constraint_error_tol=0.05)
        if tip is None or not np.isfinite(tip).all():
            warnings.warn(
                f"max_kcup highs tip solver failed for state '{state_key}'; retrying with rescaled mosek.",
                RuntimeWarning,
            )
            # min ||t||^2 subject to Ht >= c is homogeneous: t(c)/c = t(1).
            # Scale the constraint-check tolerance too, preserving the c=1 check.
            for power in (4, 8, 12, 16, 20):
                scale = 2.0 ** -power
                scaled = kcup.tip_of_stretched_cone(
                    c=scale, backend="mosek", constraint_error_tol=0.05 * scale,
                )
                if scaled is not None and np.isfinite(scaled).all():
                    tip = np.asarray(scaled) / scale
                    if np.isfinite(tip).all():
                        break
        if tip is None or not np.isfinite(tip).all():
            warnings.warn(
                f"max_kcup tip solver failed for state '{state_key}'; retrying with osqp.",
                RuntimeWarning,
            )
            tip = kcup.tip_of_stretched_cone(c=1, backend="osqp")
        if tip is None or not np.isfinite(tip).all():
            warnings.warn(
                f"max_kcup tip solver failed for state '{state_key}'; retrying with cvxopt.",
                RuntimeWarning,
            )
            # CVXOPT solves the same minimum-norm QP, unlike the LP backends.
            tip = kcup.tip_of_stretched_cone(c=1, backend="cvxopt")
        if tip is None or not np.isfinite(tip).all():
            raise ValueError(f"max_kcup could not solve the stretched cone tip for state '{state_key}'.")
        volume = float(cy.compute_cy_volume(tip))
        if not math.isfinite(volume):
            raise ValueError(f"max_kcup returned a nonfinite volume for state '{state_key}'.")
        self._volume_by_state_key[state_key] = volume
        return volume

    def __call__(
        self,
        state: CYTriangulationState,
        next_state: CYTriangulationState,
    ) -> float:
        return self.from_objectives(self.metric(state), self.metric(next_state))

    def from_objectives(self, current_volume: float, next_volume: float) -> float:
        if current_volume <= 0.0 or next_volume <= 0.0:
            raise ValueError(
                "max_kcup log volume reward requires strictly positive volumes, "
                f"but got V_current={current_volume} and V_next={next_volume}."
            )
        return math.log(next_volume) - math.log(current_volume)

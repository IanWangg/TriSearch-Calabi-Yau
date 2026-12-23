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


def lightest_axion_log_wgc_product(cy, tip) -> float:
    """Compute ln(f_lightest * S_lightest / M_pl) at `tip` using the dominant instanton basis.

    Uses the exact same divisor ordering and GLSM charge basis selection as
    `lightest_axion_log_decay_constant`, multiplying f_lightest / M_pl by the
    Euclidean D3-brane instanton action S_lightest = 2 * pi * tau_b of the
    h11-th linearly independent prime toric divisor.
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

    tau_b = float(basis_tau[-1])
    if not math.isfinite(tau_b) or tau_b <= 0.0:
        raise ValueError(f"Invalid lightest-axion divisor volume tau_b = {tau_b}.")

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
    # ln(f / M_pl) + ln(2 * pi * tau_b) = 0.5 * ln(v^T K v) + ln(sqrt(2) * tau_b)
    return float(0.5 * math.log(quad) + math.log(math.sqrt(2.0) * tau_b))


class MaxLightestAxionWGCReward(Reward):
    """Maximize ln(f_lightest * S_lightest / M_pl) at the stretched Kcup tip."""

    reward_name = "max_lightest_axion_wgc"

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
            raise ValueError("max_lightest_axion_wgc requires a materialized CYTools triangulation.")

        cy = triangulation.get_cy()
        dimension = int(cy.dimension())
        if dimension != 3:
            raise ValueError(
                "max_lightest_axion_wgc requires a Calabi-Yau threefold, "
                f"but CYTools returned dimension {dimension}."
            )

        tip = _stretched_kcup_tip(cy, state_key)
        value = lightest_axion_log_wgc_product(cy, tip)
        if not math.isfinite(value):
            raise ValueError(
                f"max_lightest_axion_wgc returned nonfinite value {value} for state '{state_key}'."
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

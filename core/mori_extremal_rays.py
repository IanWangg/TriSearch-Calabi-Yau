"""Extremal generators of a pointed cone using reusable, single-thread MOSEK LPs.

For each generator r_i, minimize r_i @ y subject to R_other @ y >= 0 and
-1 <= y <= 1. This LP is always feasible and bounded. A negative optimum
provides a separating functional; at zero optimum the LP dual supplies
nonnegative reconstruction weights. Both certificates are checked explicitly.
"""

from __future__ import annotations

import atexit
from functools import lru_cache
import os
from pathlib import Path
import time

import numpy as np


class NonPointedConeError(ValueError):
    """The cone requires CYTools' lineality-space decomposition."""


class ExtremalRaySolveError(RuntimeError):
    """No validated reconstruction or separating certificate was obtained."""


@lru_cache(maxsize=1)
def _environment(process_id):
    # The PID prevents reusing a parent's environment after a fork. Managed
    # geometry workers use spawn and each own their environment and license.
    import mosek
    from core.cytools_config import MOSEK_LICENSE_PATH

    if MOSEK_LICENSE_PATH and Path(MOSEK_LICENSE_PATH).is_file():
        os.environ.setdefault("MOSEKLM_LICENSE_FILE", MOSEK_LICENSE_PATH)
    environment = mosek.Env()
    atexit.register(environment.__exit__, None, None, None)
    return environment


def _prepare_rays(rays):
    rays = np.asarray(rays)
    if rays.ndim != 2 or rays.shape[1] == 0:
        raise ValueError("rays must be a matrix with positive ambient dimension.")
    if not np.issubdtype(rays.dtype, np.number) or not np.isfinite(rays).all():
        raise ValueError("rays must contain finite real numbers.")
    if np.iscomplexobj(rays):
        raise ValueError("rays must contain real numbers.")
    rays = rays[np.any(rays != 0, axis=1)].copy()
    if np.issubdtype(rays.dtype, np.integer) and len(rays):
        # Positive rescaling preserves directions; never flip a ray's sign.
        divisors = np.gcd.reduce(rays, axis=1)
        if np.any(divisors <= 0):
            raise ValueError("Ray coordinates exceed supported integer normalization.")
        rays //= divisors[:, None]
    rays = np.unique(rays, axis=0)
    scaled = rays.astype(np.float64)
    if len(scaled):
        scaled /= np.max(np.abs(scaled), axis=1)[:, None]
    return rays, scaled


def _configure_task(task, optimizer):
    import mosek

    task.putintparam(mosek.iparam.num_threads, 1)
    task.putintparam(mosek.iparam.optimizer, getattr(mosek.optimizertype, optimizer))
    # Presolve is important for the degenerate Mori-cap constraint systems.
    task.putintparam(mosek.iparam.presolve_use, mosek.presolvemode.on)
    task.putdouparam(mosek.dparam.basis_tol_x, 1e-9)
    task.putdouparam(mosek.dparam.basis_tol_s, 1e-9)
    task.putdouparam(mosek.dparam.optimizer_max_time, 30.0)


def _solve_checked(task, validate, diagnostics):
    """Retry an inconclusive solve once with a fresh basis and other simplex."""
    import mosek

    original = task.getintparam(mosek.iparam.optimizer)
    status = termination = None
    try:
        for attempt in range(2):
            if attempt:
                alternate = (mosek.optimizertype.primal_simplex
                             if original == mosek.optimizertype.dual_simplex
                             else mosek.optimizertype.dual_simplex)
                task.putintparam(mosek.iparam.optimizer, alternate)
                task.putintparam(mosek.iparam.sim_hotstart, mosek.simhotstart.none)
                task.putintparam(mosek.iparam.presolve_use, mosek.presolvemode.on)
                diagnostics["retries"] += 1
            termination = task.optimize()
            diagnostics["lp_solves"] += 1
            diagnostics["optimizer_sec"] += task.getdouinf(mosek.dinfitem.optimizer_time)
            status = task.getsolsta(mosek.soltype.bas)
            if termination == mosek.rescode.ok:
                result = validate(status)
                if result is not None:
                    return result
    finally:
        task.putintparam(mosek.iparam.optimizer, original)
        task.putintparam(mosek.iparam.sim_hotstart, mosek.simhotstart.free)
        task.putintparam(mosek.iparam.presolve_use, mosek.presolvemode.on)
    raise ExtremalRaySolveError(
        f"MOSEK LP remained inconclusive after two attempts: {termination}, {status}."
    )


def _pointed_functional(environment, rays, optimizer, tolerance, diagnostics):
    """Return a strictly positive functional iff the V-cone is pointed, else None."""
    import mosek

    count, dimension = rays.shape
    with environment.Task(0, 0) as task:
        _configure_task(task, optimizer)
        task.appendcons(count)
        task.appendvars(dimension)
        task.putvarboundslice(0, dimension, [mosek.boundkey.fr] * dimension,
                             [0.0] * dimension, [0.0] * dimension)
        task.putconboundslice(0, count, [mosek.boundkey.lo] * count,
                             [1.0] * count, [0.0] * count)
        for column in range(dimension):
            indices = np.flatnonzero(rays[:, column])
            task.putacol(column, indices.tolist(), rays[indices, column].tolist())

        def validate(status):
            if status == mosek.solsta.optimal:
                functional = np.asarray(task.getxx(mosek.soltype.bas))
                if np.isfinite(functional).all() and np.min(rays @ functional) >= 1.0 - tolerance:
                    return functional
            elif status == mosek.solsta.prim_infeas_cer:
                weights = np.asarray(task.gety(mosek.soltype.bas))
                scale = np.max(np.abs(weights))
                if np.isfinite(scale) and scale > 0:
                    weights = weights / scale
                    if (weights.min() >= -tolerance and weights.sum() > tolerance
                            and np.max(np.abs(rays.T @ weights)) <= tolerance):
                        return None
            return None

        # _solve_checked treats None as invalid, so wrap the result in a tuple.
        def validate_wrapped(status):
            if status == mosek.solsta.optimal:
                functional = validate(status)
                return (True, functional) if functional is not None else None
            if status == mosek.solsta.prim_infeas_cer:
                weights = np.asarray(task.gety(mosek.soltype.bas))
                scale = np.max(np.abs(weights))
                if np.isfinite(scale) and scale > 0:
                    weights = weights / scale
                    if (weights.min() >= -tolerance and weights.sum() > tolerance
                            and np.max(np.abs(rays.T @ weights)) <= tolerance):
                        return (False, None)
            return None

        is_pointed, functional = _solve_checked(task, validate_wrapped, diagnostics)
        return functional if is_pointed else None


def _pointed(environment, rays, optimizer, tolerance, diagnostics):
    """A strictly positive functional exists exactly for pointed V-cones."""
    return _pointed_functional(environment, rays, optimizer, tolerance, diagnostics) is not None


def _clarkson_reduce(environment, scaled, functional, tolerance, diagnostics):
    """Reduce a large pointed cone to a certificate-verified active superset S."""
    import mosek
    from scipy.linalg import lu_factor, lu_solve, solve_triangular

    count, dimension = scaled.shape
    cross = scaled / (scaled @ functional)[:, None]

    selected = []
    in_selected = np.zeros(count, dtype=bool)

    def mark_selected(candidate: int) -> bool:
        if not in_selected[candidate]:
            in_selected[candidate] = True
            selected.append(candidate)
            return True
        return False

    for column in range(dimension):
        mark_selected(int(np.argmin(cross[:, column])))
        mark_selected(int(np.argmax(cross[:, column])))

    fast_sifting = os.environ.get("CY_DISABLE_FAST_MORI_CAP") != "1"
    if fast_sifting and count > max(4 * dimension, 128):
        # Deterministic random-direction extrema seed true extremal generators
        # with zero LP solves; every non-selected ray still requires an explicit
        # nonnegative conic reconstruction certificate below.
        rng = np.random.default_rng(0)
        directions = rng.standard_normal((dimension, 64))
        projections = cross @ directions
        for candidate in np.argmin(projections, axis=0).tolist():
            mark_selected(int(candidate))
        for candidate in np.argmax(projections, axis=0).tolist():
            mark_selected(int(candidate))

    vars_list = list(range(dimension))
    eliminated = np.zeros(count, dtype=bool)
    seen_basis_keys: set[tuple[int, ...]] = set()

    def sift_with_basis(tight_positions: list[int], weights: np.ndarray) -> None:
        rem_idx = np.flatnonzero(~(in_selected | eliminated))
        if len(rem_idx) < 32 or not tight_positions:
            return
        if len(tight_positions) > dimension:
            tight_positions = sorted(tight_positions, key=lambda p: -float(weights[p]))[:dimension]
        basis_key = tuple(tight_positions)
        if basis_key in seen_basis_keys:
            return
        seen_basis_keys.add(basis_key)
        basis_rays = scaled[np.asarray([selected[p] for p in tight_positions], dtype=np.int64)]
        k = int(basis_rays.shape[0])
        try:
            if k == dimension:
                lu, piv = lu_factor(basis_rays.T, check_finite=False)
                cand_weights = lu_solve((lu, piv), scaled[rem_idx].T, check_finite=False)
            else:
                q_mat, r_mat = np.linalg.qr(basis_rays.T, mode="reduced")
                if np.min(np.abs(np.diag(r_mat))) <= 1e-11:
                    return
                cand_weights = solve_triangular(r_mat, q_mat.T @ scaled[rem_idx].T, check_finite=False)
        except Exception:
            return
        min_w = np.min(cand_weights, axis=0)
        cand_pos = np.flatnonzero(min_w >= -tolerance)
        if len(cand_pos) == 0:
            return
        w_sub = cand_weights[:, cand_pos]
        r_sub = scaled[rem_idx[cand_pos]]
        residual = np.max(np.abs((basis_rays.T @ w_sub).T - r_sub), axis=1)
        certified = (
            np.all(np.isfinite(w_sub), axis=0)
            & np.isfinite(residual)
            & (min_w[cand_pos] >= -tolerance)
            & (residual <= tolerance)
        )
        if np.any(certified):
            eliminated[rem_idx[cand_pos[certified]]] = True

    with environment.Task(0, 0) as task:
        _configure_task(task, "dual_simplex")
        task.putintparam(mosek.iparam.presolve_use, mosek.presolvemode.off)
        task.appendvars(dimension)
        task.putvarboundslice(0, dimension, [mosek.boundkey.ra] * dimension,
                             [-1.0] * dimension, [1.0] * dimension)

        def add_selected(ray_idx: int) -> None:
            con_idx = task.getnumcon()
            task.appendcons(1)
            row = scaled[ray_idx]
            nz = np.flatnonzero(row)
            task.putarow(con_idx, nz.tolist(), row[nz].tolist())
            task.putconbound(con_idx, mosek.boundkey.lo, 0.0, 0.0)

        for ray_idx in selected:
            add_selected(ray_idx)

        for index in range(count):
            if in_selected[index] or eliminated[index]:
                continue
            target = scaled[index]
            while not in_selected[index]:
                task.putclist(vars_list, target.tolist())
                termination = task.optimize()
                diagnostics["lp_solves"] += 1
                diagnostics["optimizer_sec"] += task.getdouinf(mosek.dinfitem.optimizer_time)
                status = task.getsolsta(mosek.soltype.bas)
                if termination != mosek.rescode.ok or status != mosek.solsta.optimal:
                    mark_selected(index)
                    add_selected(index)
                    break

                separating = np.asarray(task.getxx(mosek.soltype.bas))
                if (not np.isfinite(separating).all()
                        or np.max(np.abs(separating)) > 1.0 + tolerance
                        or np.any(scaled[selected] @ separating < -tolerance)):
                    mark_selected(index)
                    add_selected(index)
                    break

                if target @ separating < -tolerance:
                    j_star = int(np.argmin(cross @ separating))
                    if in_selected[j_star]:
                        j_star = index
                    mark_selected(j_star)
                    add_selected(j_star)
                else:
                    weights = np.asarray(task.gety(mosek.soltype.bas))
                    if (np.isfinite(weights).all() and weights.min() >= -tolerance
                            and np.max(np.abs(scaled[selected].T @ weights - target)) <= tolerance):
                        eliminated[index] = True
                        if fast_sifting:
                            skc = task.getskc(mosek.soltype.bas)
                            tight = [pos for pos, sk in enumerate(skc) if sk != mosek.stakey.bas]
                            if not tight:
                                tight = np.flatnonzero(weights > tolerance).tolist()
                            sift_with_basis(tight, weights)
                        break
                    mark_selected(index)
                    add_selected(index)
                    break

    return sorted(selected)


def mosek_cone_superset(rays, *, optimizer="primal_simplex", tolerance=1e-7, diagnostics=None):
    """Return a certificate-verified generator superset preserving cone(rays).

    Every omitted generator has an explicit nonnegative conic reconstruction
    certificate from the returned generators within ``tolerance``. Raises
    ``NonPointedConeError`` when ``cone(rays)`` contains a line.
    """
    if optimizer not in ("primal_simplex", "dual_simplex"):
        raise ValueError("optimizer must be primal_simplex or dual_simplex.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive.")
    started = time.perf_counter()
    original_count = len(rays)
    generators, scaled = _prepare_rays(rays)
    count, dimension = scaled.shape
    stats = {} if diagnostics is None else diagnostics
    stats.update(input_rays=original_count, unique_rays=count, dimension=dimension,
                 optimizer=optimizer, lp_solves=0, retries=0, optimizer_sec=0.0)
    if count <= 1:
        stats.update(superset_rays=count, total_sec=time.perf_counter() - started)
        return generators
    environment = _environment(os.getpid())
    functional = _pointed_functional(environment, scaled, optimizer, tolerance, stats)
    if functional is None:
        raise NonPointedConeError("Cone is not pointed; use the lineality-space decomposition.")
    if count > max(2 * dimension, 64) and os.environ.get("CY_MORI_DIRECT_LP") != "1":
        subset = _clarkson_reduce(environment, scaled, functional, tolerance, stats)
        generators = generators[subset]
    stats.update(superset_rays=len(generators), total_sec=time.perf_counter() - started)
    return generators


def mosek_extremal_rays(rays, *, optimizer="primal_simplex", tolerance=1e-7, diagnostics=None):
    """Return deterministically ordered primitive generators of a pointed cone.

    Integer inputs are reduced by positive GCD and exact duplicates/zero rows
    are removed. Floating inputs are not rounded or merged approximately.
    Non-pointed cones raise ``NonPointedConeError`` so callers can preserve
    CYTools' ``minimal=True`` lineality-space convention. ``diagnostics`` may
    be a caller-owned dict; it retains scalars only, never a task or geometry.
    """
    import mosek

    if optimizer not in ("primal_simplex", "dual_simplex"):
        raise ValueError("optimizer must be primal_simplex or dual_simplex.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive.")
    started = time.perf_counter()
    original_count = len(rays)
    generators, scaled = _prepare_rays(rays)
    count, dimension = scaled.shape
    stats = {} if diagnostics is None else diagnostics
    stats.update(input_rays=original_count, unique_rays=count, dimension=dimension,
                 optimizer=optimizer, lp_solves=0, retries=0, optimizer_sec=0.0)
    if count <= 1:
        stats.update(extremal_rays=count, total_sec=time.perf_counter() - started)
        return generators
    environment = _environment(os.getpid())
    functional = _pointed_functional(environment, scaled, optimizer, tolerance, stats)
    if functional is None:
        raise NonPointedConeError("Cone is not pointed; use the lineality-space decomposition.")

    # Reproduce the original direct LP benchmark (before the active-set
    # reduction) without changing the MOSEK backend or its tolerances.
    if count > max(2 * dimension, 64) and os.environ.get("CY_MORI_DIRECT_LP") != "1":
        subset = _clarkson_reduce(environment, scaled, functional, tolerance, stats)
        generators = generators[subset]
        scaled = scaled[subset]
        count = len(scaled)

    active = np.ones(count, dtype=bool)
    keep = np.ones(count, dtype=bool)
    with environment.Task(0, 0) as task:
        _configure_task(task, optimizer)
        task.appendcons(count)
        task.appendvars(dimension)
        task.putvarboundslice(0, dimension, [mosek.boundkey.ra] * dimension,
                             [-1.0] * dimension, [1.0] * dimension)
        task.putconboundslice(0, count, [mosek.boundkey.lo] * count,
                             [0.0] * count, [0.0] * count)
        for column in range(dimension):
            indices = np.flatnonzero(scaled[:, column])
            task.putacol(column, indices.tolist(), scaled[indices, column].tolist())

        for index, target in enumerate(scaled):
            active[index] = False
            task.putconbound(index, mosek.boundkey.fr, 0.0, 0.0)
            task.putclist(list(range(dimension)), target.tolist())

            def validate(status):
                if status != mosek.solsta.optimal:
                    return None
                separating = np.asarray(task.getxx(mosek.soltype.bas))
                if (not np.isfinite(separating).all()
                        or np.max(np.abs(separating)) > 1.0 + tolerance
                        or np.any(scaled[active] @ separating < -tolerance)):
                    return None
                if target @ separating < -tolerance:
                    return False
                # At optimum zero, box-bound multipliers vanish and the row
                # dual is a conic reconstruction of the candidate generator.
                weights = np.asarray(task.gety(mosek.soltype.bas))
                if (np.isfinite(weights).all() and weights.min() >= -tolerance
                        and np.max(np.abs(weights[~active])) <= tolerance
                        and np.max(np.abs(scaled.T @ weights - target)) <= tolerance):
                    return True
                return None

            try:
                redundant = _solve_checked(task, validate, stats)
            except ExtremalRaySolveError as error:
                raise ExtremalRaySolveError(f"Ray {index}/{count}: {error}") from error
            if redundant:
                keep[index] = False
            else:
                active[index] = True
                task.putconbound(index, mosek.boundkey.lo, 0.0, 0.0)
    result = generators[keep]
    stats.update(extremal_rays=len(result), total_sec=time.perf_counter() - started)
    return result

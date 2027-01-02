"""Exact incremental 2-face and 2-simplex Mori cone cap accelerator for 4D CY3 hypersurfaces.

CYTools' ``CalabiYau.mori_cone_cap(in_basis=True)`` recomputes every 2-face flip
circuit and every 2-simplex origin circuit via tens of thousands of Python
``scipy.linalg.null_space`` SVD calls on every query, even though:
  1. Each 2-face circuit depends only on one 2-face's 2D triangulation;
  2. Each origin circuit depends only on a single 2-simplex ``s2d`` and the
     fixed 4D polytope lattice points/facets (and reduces to exact 64-bit
     integer 4x4 Cramer determinants via 3x3 Plücker wedges);
  3. Replaying the cached ambient ray tuples through CPython's ``set`` in
     CYTools' exact traversal order reproduces ``cy.mori_cone_cap(in_basis=True).rays()``
     row-for-row identically (zero row-permutation sensitivity in downstream QPs);
  4. For pointed cones ``C = cone(U_g R_g)``, ``ext(C) = ext(cone(U_g S_g))``
     holds identically for any certificate-verified generator supersets
     ``ext(R_g) <= S_g <= R_g``.

Every runtime precondition (4D hypersurface, origin at index 0, bounded integer
coordinates avoiding int64 overflow, two containing facets per 2-simplex) is
checked explicitly; any unsupported geometry falls back transparently to
``cy.mori_cone_cap(in_basis=True)``.
"""

from __future__ import annotations

from collections import OrderedDict
from itertools import combinations
import os
import sys
import warnings

import numpy as np


_MAX_POLY_CONTEXTS = 8
_MAX_FACE_CACHE = 4096
_MAX_BLOCK_CACHE = 1024
_NUM_FACE_BLOCKS = 8
# |4! * 10000^4| = 2.4e17 << 2^63 - 1 (~9.22e18), guaranteeing zero int64 overflow.
_MAX_SAFE_INT64_COORD = 10_000

_POLY_CONTEXTS: OrderedDict[tuple[bytes, bytes], dict] = OrderedDict()


def clear_fast_mori_caches() -> None:
    """Release all per-process cached Mori cap contexts."""
    _POLY_CONTEXTS.clear()


def _caching_allowed() -> bool:
    if os.environ.get("CY_DISABLE_FAST_MORI_CAP") == "1":
        return False
    worker_mod = sys.modules.get("mdp.cy_geometry_worker")
    if worker_mod is not None:
        poly_cache = getattr(worker_mod, "_POLYTOPES", None)
        if poly_cache is not None and getattr(poly_cache, "max_bytes", 1) <= 0:
            return False
    return True


def _det3_wedges(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Return w in Z^(..., 4) such that det([x, a, b, c]) == x . w exactly in int64."""
    def d3(i: int, j: int, k: int) -> np.ndarray:
        return (
            a[..., i] * (b[..., j] * c[..., k] - b[..., k] * c[..., j])
            - a[..., j] * (b[..., i] * c[..., k] - b[..., k] * c[..., i])
            + a[..., k] * (b[..., i] * c[..., j] - b[..., j] * c[..., i])
        )

    return np.stack([d3(1, 2, 3), -d3(0, 2, 3), d3(0, 1, 3), -d3(0, 1, 2)], axis=-1)


def _lru_put(cache: OrderedDict, key, value, max_entries: int) -> None:
    if key in cache:
        cache.move_to_end(key)
        cache[key] = value
        return
    cache[key] = value
    while len(cache) > max_entries:
        cache.popitem(last=False)


def _get_or_build_context(cy) -> tuple[dict | None, object | None]:
    """Validate preconditions and return (polytope_context, triangulation) or (None, None)."""
    if os.environ.get("CY_DISABLE_FAST_MORI_CAP") == "1":
        return None, None
    if not (
        hasattr(cy, "ambient_variety")
        and hasattr(cy, "polytope")
        and hasattr(cy, "divisor_basis")
    ):
        return None, None
    if not getattr(cy, "_is_hypersurface", True):
        return None, None

    try:
        tri = cy.ambient_variety().triangulation()
        poly = cy.polytope()
        pts_raw = np.asarray(tri.points())
        basis_raw = np.asarray(cy.divisor_basis())
    except Exception:
        return None, None

    if (
        pts_raw.ndim != 2
        or pts_raw.shape[1] != 4
        or pts_raw.shape[0] < 5
        or not np.issubdtype(pts_raw.dtype, np.integer)
    ):
        return None, None

    pts = pts_raw.astype(np.int64, copy=False)
    if not np.all(pts[0] == 0):
        return None, None
    if int(np.max(np.abs(pts))) > _MAX_SAFE_INT64_COORD:
        return None, None

    n_pts = int(pts.shape[0])
    if not np.issubdtype(basis_raw.dtype, np.integer):
        return None, None
    basis = basis_raw.astype(np.int64, copy=False)
    if basis.ndim == 2:
        if basis.shape[1] != n_pts:
            return None, None
        h_dim = int(basis.shape[0])
    elif basis.ndim == 1:
        if len(basis) == 0 or int(np.min(basis)) < 0 or int(np.max(basis)) >= n_pts:
            return None, None
        h_dim = int(len(basis))
    else:
        return None, None

    use_cache = _caching_allowed()
    ctx_key = (pts.tobytes(), basis.tobytes())
    if use_cache and ctx_key in _POLY_CONTEXTS:
        _POLY_CONTEXTS.move_to_end(ctx_key)
        return _POLY_CONTEXTS[ctx_key], tri

    facets = [
        frozenset(int(x) for x in tri.points_to_indices(f.boundary_points()))
        for f in poly.facets()
    ]
    twofaces = [
        tuple(int(x) for x in tri.points_to_indices(f.points()))
        for f in poly.faces(2)
    ]
    twofaces_sets = [set(fpts) for fpts in twofaces]
    twofaces_fsets = [frozenset(fpts) for fpts in twofaces]
    pt_to_faces: list[set[int]] = [set() for _ in range(n_pts)]
    for fi, fpts in enumerate(twofaces):
        for p_idx in fpts:
            if 0 <= p_idx < n_pts:
                pt_to_faces[p_idx].add(fi)

    ctx = {
        "pts4": pts,
        "pts_ext": np.hstack([pts, np.ones((n_pts, 1), dtype=np.int64)]),
        "n_pts": n_pts,
        "basis": basis,
        "h_dim": h_dim,
        "facets": facets,
        "twofaces": twofaces,
        "twofaces_sets": twofaces_sets,
        "twofaces_fsets": twofaces_fsets,
        "pt_to_faces": pt_to_faces,
        "ray_id_map": {},
        "proj_table": np.zeros((0, h_dim), dtype=np.int64),
        "s2d_origin_cache": {},
        "face_flip_cache": OrderedDict(),
        "face_ids_cache": OrderedDict(),
        "face_sup_cache": OrderedDict(),
        "block_sup_cache": OrderedDict(),
    }
    if use_cache:
        _lru_put(_POLY_CONTEXTS, ctx_key, ctx, _MAX_POLY_CONTEXTS)
    return ctx, tri


def _intern_ambient_rays(ctx: dict, ray_tuples: list[tuple[tuple[int, int], ...]] | tuple[tuple[tuple[int, int], ...], ...]) -> np.ndarray:
    if not ray_tuples:
        return np.zeros(0, dtype=np.int32)
    rmap: dict = ctx["ray_id_map"]
    out_ids: list[int] = []
    new_tuples: list[tuple[tuple[int, int], ...]] = []
    for r in ray_tuples:
        rid = rmap.get(r)
        if rid is None:
            rid = len(rmap)
            rmap[r] = rid
            new_tuples.append(r)
        out_ids.append(rid)
    if new_tuples:
        n_pts = ctx["n_pts"]
        basis = ctx["basis"]
        mat = np.zeros((len(new_tuples), n_pts), dtype=np.int64)
        for row_i, r in enumerate(new_tuples):
            for col_i, val_i in r:
                mat[row_i, col_i] = val_i
        proj = (mat @ basis.T) if basis.ndim == 2 else mat[:, basis]
        table = ctx["proj_table"]
        ctx["proj_table"] = np.vstack([table, proj]) if len(table) else proj
    return np.unique(np.asarray(out_ids, dtype=np.int32))


def _s2d_origin_rays(
    ctx: dict,
    s2d_fset: frozenset[int],
) -> tuple[tuple[tuple[tuple[int, int], ...], ...], np.ndarray] | None:
    """Return (ordered_ray_tuples, unique_ray_ids) for all origin circuits of 2-simplex `s2d_fset`."""
    if len(s2d_fset) != 3:
        return None
    s2d_order = tuple(s2d_fset)
    cached = ctx["s2d_origin_cache"].get(s2d_order)
    if cached is not None:
        return cached

    from cytools.utils import gcd_list
    from scipy.linalg import null_space

    pts4 = ctx["pts4"]
    pts_ext = ctx["pts_ext"]
    facets = ctx["facets"]
    f1 = f2 = None
    for ff in facets:
        if s2d_fset.issubset(ff):
            if f1 is None:
                f1 = ff
            else:
                f2 = ff
                break
    if f1 is None or f2 is None:
        return None

    # Preserve CYTools' exact frozenset.difference iteration order for (p1, p2).
    p1_list = np.asarray([int(x) for x in f1.difference(f2)], dtype=np.int64)
    p2_list = np.asarray([int(x) for x in f2.difference(f1)], dtype=np.int64)
    ray_tuples: list[tuple[tuple[int, int], ...]] = []

    if len(p1_list) > 0 and len(p2_list) > 0:
        a, b, c = s2d_order
        va, vb, vc = pts4[a], pts4[b], pts4[c]
        w_abc = _det3_wedges(va, vb, vc)
        if not np.any(w_abc != 0):
            return None

        vp1 = pts4[p1_list]
        vp2 = pts4[p2_list]
        n1, n2 = len(p1_list), len(p2_list)

        c0 = np.broadcast_to((vp2 @ w_abc)[None, :], (n1, n2)).copy()
        c1 = np.broadcast_to(-(vp1 @ w_abc)[:, None], (n1, n2)).copy()
        w_p1_bc = _det3_wedges(vp1, np.broadcast_to(vb, (n1, 4)), np.broadcast_to(vc, (n1, 4)))
        w_p1_ac = _det3_wedges(vp1, np.broadcast_to(va, (n1, 4)), np.broadcast_to(vc, (n1, 4)))
        w_p1_ab = _det3_wedges(vp1, np.broadcast_to(va, (n1, 4)), np.broadcast_to(vb, (n1, 4)))
        c2 = -(w_p1_bc @ vp2.T)
        c3 = w_p1_ac @ vp2.T
        c4 = -(w_p1_ab @ vp2.T)
        c5 = -(c0 + c1 + c2 + c3 + c4)
        coeffs = np.stack([c0, c1, c2, c3, c4, c5], axis=-1)

        rank4_mask = np.any(coeffs[..., :5] != 0, axis=-1)
        has_degen = not bool(np.all(rank4_mask))
        comm_pts = (a, b, c, 0)

        if has_degen:
            # Handle degenerate pairs inline in exact (di, dj) loop order.
            for di in range(n1):
                p1_i = int(p1_list[di])
                for dj in range(n2):
                    p2_j = int(p2_list[dj])
                    if not rank4_mask[di, dj] or coeffs[di, dj, 0] == 0:
                        mm = np.empty((6, 5), dtype=int)
                        mm[:2, :] = pts_ext[[p1_i, p2_j]]
                        mm[2:, :] = pts_ext[[a, b, c, 0]]
                        vv = null_space(mm.T)
                        if vv.shape[1] != 1:
                            warnings.warn(f"Kernel dimension {vv.shape[1]}.")
                            continue
                        vv = vv[:, 0]
                        if vv[0] < 0:
                            vv *= -1
                        gg = gcd_list(vv)
                        row_v = [int(round(x / gg)) for x in vv]
                    else:
                        raw_cv = coeffs[di, dj].copy()
                        if raw_cv[0] < 0:
                            raw_cv = -raw_cv
                        gg_i = int(np.gcd.reduce(np.abs(raw_cv)))
                        if gg_i <= 0:
                            return None
                        row_v = (raw_cv // gg_i).tolist()

                    full_v = sorted(
                        [(p1_i, row_v[0]), (p2_j, row_v[1])]
                        + [(comm_pts[k], row_v[k + 2]) for k in range(4) if row_v[k + 2]]
                    )
                    if full_v[0][0] == 0 and full_v[0][1] == 0:
                        continue
                    if full_v[0][0] == 0 and full_v[0][1] > 0:
                        continue
                    ray_tuples.append(tuple(full_v))
        else:
            cv = coeffs.reshape(-1, 6).copy()
            z0 = cv[:, 0] == 0
            neg = cv[:, 0] < 0
            cv[neg] = -cv[neg]
            g = np.gcd.reduce(np.abs(cv), axis=1)
            if np.any(g <= 0):
                return None
            cv //= g[:, None]
            p1_v = np.repeat(p1_list, n2)
            p2_v = np.tile(p2_list, n1)

            for idx_k in range(len(cv)):
                p1_i = int(p1_v[idx_k])
                p2_j = int(p2_v[idx_k])
                if z0[idx_k]:
                    mm = np.empty((6, 5), dtype=int)
                    mm[:2, :] = pts_ext[[p1_i, p2_j]]
                    mm[2:, :] = pts_ext[[a, b, c, 0]]
                    vv = null_space(mm.T)
                    if vv.shape[1] != 1:
                        warnings.warn(f"Kernel dimension {vv.shape[1]}.")
                        continue
                    vv = vv[:, 0]
                    if vv[0] < 0:
                        vv *= -1
                    gg = gcd_list(vv)
                    row_v = [int(round(x / gg)) for x in vv]
                else:
                    row_v = cv[idx_k].tolist()

                full_v = sorted(
                    [(p1_i, row_v[0]), (p2_j, row_v[1])]
                    + [(comm_pts[k], row_v[k + 2]) for k in range(4) if row_v[k + 2]]
                )
                if full_v[0][0] == 0 and full_v[0][1] == 0:
                    continue
                if full_v[0][0] == 0 and full_v[0][1] > 0:
                    continue
                ray_tuples.append(tuple(full_v))

    tuples_out = tuple(ray_tuples)
    ids = _intern_ambient_rays(ctx, tuples_out)
    out = (tuples_out, ids)
    ctx["s2d_origin_cache"][s2d_order] = out
    return out


def _face_flip_rays(
    ctx: dict,
    fi: int,
    simps_ordered: tuple[frozenset[int], ...],
) -> tuple[tuple[tuple[tuple[int, int], ...], ...], np.ndarray]:
    """Return (ordered_2face_ray_tuples, unique_ray_ids) for 2-face `fi`."""
    if len(ctx["twofaces"][fi]) < 4:
        return (), np.zeros(0, dtype=np.int32)
    fkey = (fi, simps_ordered)
    flip_cache: OrderedDict = ctx["face_flip_cache"]
    if fkey in flip_cache:
        flip_cache.move_to_end(fkey)
        return flip_cache[fkey]

    from cytools.utils import gcd_list
    from scipy.linalg import null_space

    pts_ext = ctx["pts_ext"]
    f_rays: list[tuple[tuple[int, int], ...]] = []
    m = np.empty((4, 5), dtype=int)
    for i in range(len(simps_ordered)):
        si = simps_ordered[i]
        for j in range(i + 1, len(simps_ordered)):
            sj = simps_ordered[j]
            comm_pts = list(si & sj)
            if len(comm_pts) == 2:
                diff_pts = list(si ^ sj)
                m[:2, :] = pts_ext[diff_pts]
                m[2:, :] = pts_ext[comm_pts]
                v = null_space(m.T)[:, 0]
                if v[0] < 0:
                    v *= -1
                g = gcd_list(v)
                v = [int(round(x / g)) for x in v]
                full_v = (
                    [(diff_pts[k], v[k]) for k in range(2)]
                    + [(comm_pts[k], v[k + 2]) for k in range(2) if v[k + 2]]
                )
                f_rays.append(tuple(sorted(full_v)))

    tuples_out = tuple(f_rays)
    ids = _intern_ambient_rays(ctx, tuples_out)
    out = (tuples_out, ids)
    _lru_put(flip_cache, fkey, out, _MAX_FACE_CACHE)
    return out


def _face_all_ray_ids(
    ctx: dict,
    fi: int,
    simps_ordered: tuple[frozenset[int], ...],
    f_tris_canon: tuple[tuple[int, int, int], ...],
) -> np.ndarray | None:
    fkey = (fi, f_tris_canon)
    face_cache: OrderedDict = ctx["face_ids_cache"]
    if fkey in face_cache:
        face_cache.move_to_end(fkey)
        return face_cache[fkey]

    parts: list[np.ndarray] = []
    if len(ctx["twofaces"][fi]) >= 4:
        _, flip_ids = _face_flip_rays(ctx, fi, simps_ordered)
        if len(flip_ids):
            parts.append(flip_ids)

    for s2d_fset in simps_ordered:
        s_res = _s2d_origin_rays(ctx, s2d_fset)
        if s_res is None:
            return None
        if len(s_res[1]):
            parts.append(s_res[1])

    ids = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int32)
    _lru_put(face_cache, fkey, ids, _MAX_FACE_CACHE)
    return ids


def _extract_twoface_state(
    ctx: dict,
    tri,
) -> tuple[
    list[tuple[frozenset[int], ...]],
    tuple[frozenset[int], ...],
    list[tuple[tuple[int, int, int], ...]],
] | None:
    """Extract per-2-face ordered `frozenset` simplices and `simp_2d_all` matching CYTools' exact set order."""
    p2f = ctx["pt_to_faces"]
    n_pts = ctx["n_pts"]
    twofaces = ctx["twofaces"]
    twofaces_sets = ctx["twofaces_sets"]
    twofaces_fsets = ctx["twofaces_fsets"]

    simps_arr = np.asarray(tri.simplices(), dtype=np.int64)
    if simps_arr.ndim != 2 or simps_arr.shape[1] < 3:
        return None
    simps_list = simps_arr.tolist()
    s_sets: list[set[int]] = []
    face_hits: list[list[int]] = [[] for _ in range(len(twofaces))]

    for s_idx, s in enumerate(simps_list):
        s_int = [int(v) for v in s]
        s_sorted = sorted(s_int)
        if s_sorted[0] < 0 or s_sorted[-1] >= n_pts:
            return None
        s_sets.append(set(s_int))
        for a, b, c in combinations(s_sorted, 3):
            common = p2f[a] & p2f[b] & p2f[c]
            if common:
                for fi in common:
                    hits = face_hits[fi]
                    if not hits or hits[-1] != s_idx:
                        hits.append(s_idx)

    face_simps_ordered: list[tuple[frozenset[int], ...]] = []
    face_tris_canon: list[tuple[tuple[int, int, int], ...]] = []
    simp_2d_all: set[frozenset[int]] = set()

    for fi, fpts in enumerate(twofaces):
        if len(fpts) < 4:
            if len(fpts) != 3:
                return None
            ss0 = twofaces_fsets[fi]
            simp_2d_all.add(ss0)
            face_simps_ordered.append((ss0,))
            a, b, c = sorted(fpts)
            face_tris_canon.append(((a, b, c),))
        else:
            f_set = twofaces_sets[fi]
            simp_2d: set[frozenset[int]] = set()
            for s_idx in face_hits[fi]:
                inters = f_set & s_sets[s_idx]
                if len(inters) == 3:
                    ss = frozenset(inters)
                    simp_2d.add(ss)
                    simp_2d_all.add(ss)
            ordered_tuple = tuple(simp_2d)
            face_simps_ordered.append(ordered_tuple)
            face_tris_canon.append(
                tuple(sorted(tuple(sorted(ss)) for ss in ordered_tuple))
            )

    return face_simps_ordered, tuple(simp_2d_all), face_tris_canon


def fast_mori_cone_cap_in_basis(cy):
    """Return a CYTools ``Cone`` whose ``.rays()`` equals ``cy.mori_cone_cap(in_basis=True).rays()`` bit-for-bit."""
    from cytools.cone import Cone

    ctx, tri = _get_or_build_context(cy)
    if ctx is None:
        return cy.mori_cone_cap(in_basis=True)

    state = _extract_twoface_state(ctx, tri)
    if state is None:
        return cy.mori_cone_cap(in_basis=True)
    face_simps_ordered, simp_2d_all_ordered, _ = state

    mori_cap_rays: set[tuple[tuple[int, int], ...]] = set()
    twofaces = ctx["twofaces"]
    for fi, simps_ordered in enumerate(face_simps_ordered):
        if len(twofaces[fi]) >= 4:
            f_tuples, _ = _face_flip_rays(ctx, fi, simps_ordered)
            if f_tuples:
                mori_cap_rays.update(f_tuples)

    for s2d_fset in simp_2d_all_ordered:
        s_res = _s2d_origin_rays(ctx, s2d_fset)
        if s_res is None:
            return cy.mori_cone_cap(in_basis=True)
        if s_res[0]:
            mori_cap_rays.update(s_res[0])

    if not mori_cap_rays:
        return Cone(np.zeros((0, ctx["h_dim"]), dtype=np.int64), check=False)
    rmap = ctx["ray_id_map"]
    ordered_ids = np.fromiter(
        (rmap[r] for r in mori_cap_rays),
        dtype=np.int32,
        count=len(mori_cap_rays),
    )
    proj_rows = np.ascontiguousarray(ctx["proj_table"][ordered_ids])
    return Cone(proj_rows, check=False)


def fast_mori_cap_extremal_count(cy, *, backend: str = "mosek") -> float:
    """Return exact extremal ray count of ``cy.mori_cone_cap(in_basis=True)``."""
    if backend not in ("cytools", "mosek"):
        raise ValueError(f"Unknown Mori cap backend {backend!r}; expected ('cytools', 'mosek').")

    if backend == "cytools":
        return float(len(fast_mori_cone_cap_in_basis(cy).extremal_rays()))

    from core.mori_extremal_rays import NonPointedConeError, mosek_cone_superset, mosek_extremal_rays

    ctx, tri = _get_or_build_context(cy)
    if ctx is None or os.environ.get("CY_MORI_DIRECT_LP") == "1":
        cap = fast_mori_cone_cap_in_basis(cy) if ctx is not None else cy.mori_cone_cap(in_basis=True)
        try:
            return float(len(mosek_extremal_rays(cap.rays())))
        except NonPointedConeError:
            return float(len(cap.extremal_rays()))

    state = _extract_twoface_state(ctx, tri)
    if state is None:
        cap = cy.mori_cone_cap(in_basis=True)
        try:
            return float(len(mosek_extremal_rays(cap.rays())))
        except NonPointedConeError:
            return float(len(cap.extremal_rays()))
    face_simps_ordered, _, all_f_tris = state

    for fi, (simps_ordered, f_tris) in enumerate(zip(face_simps_ordered, all_f_tris)):
        if _face_all_ray_ids(ctx, fi, simps_ordered, f_tris) is None:
            cap = cy.mori_cone_cap(in_basis=True)
            try:
                return float(len(mosek_extremal_rays(cap.rays())))
            except NonPointedConeError:
                return float(len(cap.extremal_rays()))

    try:
        face_sup_cache: OrderedDict = ctx["face_sup_cache"]
        block_sup_cache: OrderedDict = ctx["block_sup_cache"]
        n_faces = len(all_f_tris)
        block_size = max(1, (n_faces + _NUM_FACE_BLOCKS - 1) // _NUM_FACE_BLOCKS)
        block_supersets: list[np.ndarray] = []

        for b_start in range(0, n_faces, block_size):
            b_end = min(n_faces, b_start + block_size)
            b_key = (b_start, b_end, tuple(all_f_tris[b_start:b_end]))
            if b_key in block_sup_cache:
                block_sup_cache.move_to_end(b_key)
                b_sup = block_sup_cache[b_key]
            else:
                face_parts: list[np.ndarray] = []
                for fi in range(b_start, b_end):
                    f_tris = all_f_tris[fi]
                    fk = (fi, f_tris)
                    if fk in face_sup_cache:
                        face_sup_cache.move_to_end(fk)
                        f_sup = face_sup_cache[fk]
                    else:
                        f_ids = ctx["face_ids_cache"][fk]
                        f_rays = ctx["proj_table"][f_ids]
                        f_sup = mosek_cone_superset(f_rays) if len(f_rays) else f_rays
                        _lru_put(face_sup_cache, fk, f_sup, _MAX_FACE_CACHE)
                    if len(f_sup):
                        face_parts.append(f_sup)
                if face_parts:
                    merged_block = np.vstack(face_parts)
                    b_sup = mosek_cone_superset(merged_block)
                else:
                    b_sup = np.zeros((0, ctx["h_dim"]), dtype=np.int64)
                _lru_put(block_sup_cache, b_key, b_sup, _MAX_BLOCK_CACHE)
            if len(b_sup):
                block_supersets.append(b_sup)

        if not block_supersets:
            return 0.0
        root_candidates = np.vstack(block_supersets)
        return float(len(mosek_extremal_rays(root_candidates)))
    except NonPointedConeError:
        return float(len(fast_mori_cone_cap_in_basis(cy).extremal_rays()))

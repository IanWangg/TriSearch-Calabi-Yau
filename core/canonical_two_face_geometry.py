"""Pure canonical GL(4,Z)-invariant 2-face algebraic geometry representation (v3).

Zero statistical or heuristic features: no pairing histograms, degree counts,
flippability flags, mean charges, or sorted/scrambled circuit magnitudes.

Every state consists strictly of canonical mathematical objects of the reflexive
polytope P and its 2-face triangulation q(T):
  Static (shared across all triangulations of the same polytope):
    - pairings: (M, N_F) full untruncated integer pairing matrix <u_F, v_i> >= -1
    - pi_q:     (M, M) canonical orthogonal projector onto ker(V^T) = ker(P^T) (GLSM subspace)
    - q_basis:  (h, M) orthonormal basis of im(Pi_Q), used only inside O(h)-invariant spectral ops
  Dynamic (changes only on the mutated 2-face in a single-face jump):
    - tri_points:     (T, 3) merged point indices of every 2-face triangle
    - tri_kappa:      (T,)   exact Batyrev triple intersection weight l(Theta*) for each triangle
    - tri_facets:     (T, 2) pair of facets (F, G) whose intersection contains the triangle
    - circuit_points: (C, 4) exact ordered (a, b, c, d) point indices for each interior edge
    - circuit_alpha:  (C, 4) exact signed primitive affine relation (alpha_a, alpha_b, alpha_c, alpha_d)
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
import torch

from core.two_face_geometry_v2 import _choose_plane_axes
from core.two_face_invariant_features import facet_normals, merge_points


@dataclass(frozen=True)
class CanonicalPolytopeStatic:
    """Static GL(4,Z)-invariant canonical algebraic data for one 4D reflexive polytope."""

    points_int: np.ndarray            # (M, 4) int64
    facets: np.ndarray                # (N_F, 4) int64 primitive inward normals
    pairings: np.ndarray              # (M, N_F) int64 full <u_F, v_i>
    pi_q: np.ndarray                  # (M, M) float32 exact orthogonal projector onto ker(V^T)
    q_basis: np.ndarray               # (h, M) float32 orthonormal basis of im(Pi_Q)
    face_point_indices: tuple[tuple[int, ...], ...]
    face_plane_axes: tuple[tuple[int, int], ...]
    face_facets: np.ndarray           # (N_2, 2) int64 incident facet pair (F, G) per 2-face
    face_l_dual: np.ndarray           # (N_2,) float32 dual 1-face length l(Theta*) = kappa_{ijk}
    label_to_point: dict[int, int]

    @property
    def num_points(self) -> int:
        return int(self.points_int.shape[0])

    @property
    def num_facets(self) -> int:
        return int(self.facets.shape[0])

    @property
    def num_faces(self) -> int:
        return len(self.face_point_indices)

    @property
    def h_dim(self) -> int:
        return int(self.q_basis.shape[0])


@dataclass(frozen=True)
class CanonicalFaceLocal:
    """Cached canonical 2-simplex and signed 4-point Mori circuit data for one 2-face."""

    tri_points: np.ndarray            # (T_f, 3) int64
    tri_kappa: np.ndarray             # (T_f,) float32
    tri_facets: np.ndarray            # (T_f, 2) int64
    circuit_points: np.ndarray        # (C_f, 4) int64 ordered (a, b, c, d)
    circuit_alpha: np.ndarray         # (C_f, 4) float32 signed (alpha_a, alpha_b, alpha_c, alpha_d)


@dataclass
class CanonicalStateData:
    """Unbatched canonical algebraic state for StateSurrogateV3 (CanonicalCYPairformer)."""

    pairings: torch.Tensor            # (M, N_F) float32
    pi_q: torch.Tensor                # (M, M) float32
    q_basis: torch.Tensor             # (h, M) float32
    tri_points: torch.Tensor          # (T, 3) long
    tri_kappa: torch.Tensor           # (T,) float32
    tri_facets: torch.Tensor          # (T, 2) long
    circuit_points: torch.Tensor      # (C, 4) long
    circuit_alpha: torch.Tensor       # (C, 4) float32
    num_points: int
    num_facets: int
    h_dim: int
    num_triangles: int
    num_circuits: int
    observation_kind: str = "canonical_v3"


def _compute_glsm_subspace(points_int: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact GL(4,R)-invariant orthogonal projector Pi_Q and orthonormal basis Q_basis."""
    v = np.asarray(points_int, dtype=np.float64)
    m, d = v.shape
    if d != 4 or m <= 4:
        raise ValueError(f"Expected (M, 4) lattice points with M > 4, got shape {v.shape}.")
    u_mat, s_vals, _ = np.linalg.svd(v, full_matrices=True)
    rank = int(np.sum(s_vals > 1e-8 * max(float(s_vals[0]), 1.0)))
    if rank != 4:
        raise ValueError(f"Lattice point configuration must have rank 4, got rank {rank}.")
    u_q = u_mat[:, 4:]  # (M, M - 4) orthonormal basis of ker(V^T)
    pi_q = u_q @ u_q.T
    pi_q = 0.5 * (pi_q + pi_q.T)
    return pi_q.astype(np.float32), u_q.T.astype(np.float32)


def build_canonical_static_from_points(
    points_int: np.ndarray,
    face_point_lists: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    label_to_point: dict[int, int] | None = None,
) -> CanonicalPolytopeStatic:
    """Build static GL(4,Z)-invariant canonical algebraic data from merged points and 2-faces."""
    pts = np.asarray(points_int, dtype=np.int64)
    facets = facet_normals(pts)
    pairings = pts @ facets.T  # (M, N_F) full untruncated integer pairings
    pi_q, q_basis = _compute_glsm_subspace(pts)

    norm_faces = [tuple(sorted(set(int(p) for p in fpts))) for fpts in face_point_lists]
    face_plane_axes = []
    face_facets = []
    face_l_dual = []
    for uniq in norm_faces:
        face_plane_axes.append(_choose_plane_axes(pts, uniq))
        inc_facets = np.nonzero((pairings[list(uniq)] == -1).all(axis=0))[0]
        if len(inc_facets) == 2:
            f0, f1 = int(inc_facets[0]), int(inc_facets[1])
            l_dual = int(np.gcd.reduce(np.abs(facets[f0] - facets[f1])))
        elif len(inc_facets) > 2:
            best_pair = (int(inc_facets[0]), int(inc_facets[1]))
            best_l = 0
            for a, b in combinations(inc_facets.tolist(), 2):
                cand_l = int(np.gcd.reduce(np.abs(facets[a] - facets[b])))
                if cand_l > best_l:
                    best_l = cand_l
                    best_pair = (int(a), int(b))
            f0, f1 = best_pair
            l_dual = max(best_l, 1)
        else:
            raise ValueError(f"2-face {uniq} lies on fewer than 2 facets ({len(inc_facets)}).")
        face_facets.append((f0, f1))
        face_l_dual.append(float(l_dual))

    return CanonicalPolytopeStatic(
        points_int=pts,
        facets=facets,
        pairings=pairings,
        pi_q=pi_q,
        q_basis=q_basis,
        face_point_indices=tuple(norm_faces),
        face_plane_axes=tuple(face_plane_axes),
        face_facets=np.asarray(face_facets, dtype=np.int64),
        face_l_dual=np.asarray(face_l_dual, dtype=np.float32),
        label_to_point=dict(label_to_point or {}),
    )


def compute_canonical_face_local(
    static_inv: CanonicalPolytopeStatic,
    face_idx: int,
    triangles_pt: tuple[tuple[int, int, int], ...],
) -> CanonicalFaceLocal:
    """Extract canonical triangles and exact signed 4-point Mori circuits for one 2-face."""
    tri_arr = np.asarray(triangles_pt, dtype=np.int64).reshape(-1, 3)
    t_cnt = int(tri_arr.shape[0])
    if t_cnt == 0:
        raise ValueError(f"Face {face_idx} has zero triangles.")

    p_ax, q_ax = static_inv.face_plane_axes[face_idx]
    pts = static_inv.points_int
    l_dual = float(static_inv.face_l_dual[face_idx])
    f0, f1 = int(static_inv.face_facets[face_idx, 0]), int(static_inv.face_facets[face_idx, 1])

    edge_inc: dict[tuple[int, int], list[int]] = {}
    for a, b, c in tri_arr.tolist():
        edge_inc.setdefault((a, b) if a < b else (b, a), []).append(c)
        edge_inc.setdefault((a, c) if a < c else (c, a), []).append(b)
        edge_inc.setdefault((b, c) if b < c else (c, b), []).append(a)

    circ_pts = []
    circ_alp = []
    for (a, b), opp in sorted(edge_inc.items()):
        if len(opp) > 2:
            raise ValueError(f"Non-manifold triangle edge {(a, b)} in 2-face {face_idx}.")
        if len(opp) != 2:
            continue
        c, d = (opp[0], opp[1]) if opp[0] < opp[1] else (opp[1], opp[0])

        va_p, va_q = int(pts[a, p_ax]), int(pts[a, q_ax])
        vb_p, vb_q = int(pts[b, p_ax]), int(pts[b, q_ax])
        vc_p, vc_q = int(pts[c, p_ax]), int(pts[c, q_ax])
        vd_p, vd_q = int(pts[d, p_ax]), int(pts[d, q_ax])

        d_bcd = (vc_p - vb_p) * (vd_q - vb_q) - (vc_q - vb_q) * (vd_p - vb_p)
        d_acd = (vc_p - va_p) * (vd_q - va_q) - (vc_q - va_q) * (vd_p - va_p)
        d_abd = (vb_p - va_p) * (vd_q - va_q) - (vb_q - va_q) * (vd_p - va_p)
        d_abc = (vb_p - va_p) * (vc_q - va_q) - (vb_q - va_q) * (vc_p - va_p)

        alpha_a = d_bcd
        alpha_b = -d_acd
        alpha_c = d_abd
        alpha_d = -d_abc
        g = math.gcd(math.gcd(abs(alpha_a), abs(alpha_b)), math.gcd(abs(alpha_c), abs(alpha_d)))
        if g == 0:
            raise ValueError(f"Degenerate zero circuit on edge {(a, b)} of face {face_idx}.")
        alpha_a //= g
        alpha_b //= g
        alpha_c //= g
        alpha_d //= g
        if alpha_c < 0 or (alpha_c == 0 and alpha_d < 0):
            alpha_a, alpha_b, alpha_c, alpha_d = -alpha_a, -alpha_b, -alpha_c, -alpha_d

        circ_pts.append((a, b, c, d))
        circ_alp.append((float(alpha_a), float(alpha_b), float(alpha_c), float(alpha_d)))

    tri_kappa = np.full((t_cnt,), l_dual, dtype=np.float32)
    tri_facets = np.broadcast_to(np.array([[f0, f1]], dtype=np.int64), (t_cnt, 2)).copy()
    if circ_pts:
        cp_arr = np.asarray(circ_pts, dtype=np.int64)
        ca_arr = np.asarray(circ_alp, dtype=np.float32)
    else:
        cp_arr = np.zeros((0, 4), dtype=np.int64)
        ca_arr = np.zeros((0, 4), dtype=np.float32)

    return CanonicalFaceLocal(
        tri_points=tri_arr,
        tri_kappa=tri_kappa,
        tri_facets=tri_facets,
        circuit_points=cp_arr,
        circuit_alpha=ca_arr,
    )


def assemble_canonical_state(
    static_inv: CanonicalPolytopeStatic,
    face_locals: list[CanonicalFaceLocal] | tuple[CanonicalFaceLocal, ...],
) -> CanonicalStateData:
    """Assemble a CanonicalStateData from static polytope algebra and per-face local data."""
    tri_pts = np.concatenate([fg.tri_points for fg in face_locals], axis=0)
    tri_kap = np.concatenate([fg.tri_kappa for fg in face_locals], axis=0)
    tri_fac = np.concatenate([fg.tri_facets for fg in face_locals], axis=0)
    non_empty_c = [fg for fg in face_locals if fg.circuit_points.shape[0] > 0]
    if non_empty_c:
        circ_pts = np.concatenate([fg.circuit_points for fg in non_empty_c], axis=0)
        circ_alp = np.concatenate([fg.circuit_alpha for fg in non_empty_c], axis=0)
    else:
        circ_pts = np.zeros((0, 4), dtype=np.int64)
        circ_alp = np.zeros((0, 4), dtype=np.float32)

    return CanonicalStateData(
        pairings=torch.from_numpy(static_inv.pairings.astype(np.float32)),
        pi_q=torch.from_numpy(static_inv.pi_q.copy()),
        q_basis=torch.from_numpy(static_inv.q_basis.copy()),
        tri_points=torch.from_numpy(tri_pts),
        tri_kappa=torch.from_numpy(tri_kap),
        tri_facets=torch.from_numpy(tri_fac),
        circuit_points=torch.from_numpy(circ_pts),
        circuit_alpha=torch.from_numpy(circ_alp),
        num_points=static_inv.num_points,
        num_facets=static_inv.num_facets,
        h_dim=static_inv.h_dim,
        num_triangles=int(tri_pts.shape[0]),
        num_circuits=int(circ_pts.shape[0]),
    )


class CanonicalStateBuilder:
    """Cached builder for CanonicalStateData with fast single-face mutation assembly."""

    def __init__(self, max_polytopes: int = 256, max_face_entries: int = 100_000):
        self._static_cache: OrderedDict[object, CanonicalPolytopeStatic] = OrderedDict()
        self._face_cache: OrderedDict[tuple, CanonicalFaceLocal] = OrderedDict()
        self._max_polytopes = int(max_polytopes)
        self._max_face_entries = int(max_face_entries)

    def get_static_from_two_face_data(self, poly_key, data) -> tuple[CanonicalPolytopeStatic, np.ndarray]:
        coords = np.rint(data.x.detach().cpu().double().numpy()).astype(np.int64)
        point_index, unique_pts = merge_points(coords)
        cached = self._static_cache.get(poly_key)
        if cached is not None:
            self._static_cache.move_to_end(poly_key)
            return cached, point_index
        node_face = data.node_face.detach().cpu().numpy().astype(np.int64)
        num_faces = int(data.num_faces)
        face_pts = [tuple(sorted(set(point_index[node_face == f].tolist()))) for f in range(num_faces)]
        static_inv = build_canonical_static_from_points(unique_pts, face_pts)
        self._static_cache[poly_key] = static_inv
        if len(self._static_cache) > self._max_polytopes:
            self._static_cache.popitem(last=False)
        return static_inv, point_index

    def get_static_from_configuration(self, configuration) -> CanonicalPolytopeStatic:
        from mdp.cy_state_record import canonical_simplices

        cached = self._static_cache.get(configuration)
        if cached is not None:
            self._static_cache.move_to_end(configuration)
            return cached
        coord_by_label = dict(zip(configuration.labels, configuration.points))
        canonical_faces = canonical_simplices(configuration.two_face_labels)
        ordered_labels, ordered_coords = [], []
        for labels in canonical_faces:
            for lbl in labels:
                ordered_labels.append(int(lbl))
                ordered_coords.append(coord_by_label[lbl])
        pts_arr = np.asarray(ordered_coords, dtype=np.int64)
        point_index, unique_pts = merge_points(pts_arr)
        label_to_point = {lbl: int(pid) for lbl, pid in zip(ordered_labels, point_index.tolist())}
        face_pts = [tuple(sorted({label_to_point[int(lbl)] for lbl in labels})) for labels in canonical_faces]
        static_inv = build_canonical_static_from_points(unique_pts, face_pts, label_to_point=label_to_point)
        self._static_cache[configuration] = static_inv
        if len(self._static_cache) > self._max_polytopes:
            self._static_cache.popitem(last=False)
        return static_inv

    def get_face_local(
        self,
        poly_key,
        static_inv: CanonicalPolytopeStatic,
        face_idx: int,
        triangles_pt: tuple[tuple[int, int, int], ...],
    ) -> CanonicalFaceLocal:
        key = (poly_key, int(face_idx), triangles_pt)
        cached = self._face_cache.get(key)
        if cached is not None:
            self._face_cache.move_to_end(key)
            return cached
        fg = compute_canonical_face_local(static_inv, face_idx, triangles_pt)
        self._face_cache[key] = fg
        if len(self._face_cache) > self._max_face_entries:
            self._face_cache.popitem(last=False)
        return fg

    def build_from_two_face_data(self, poly_key, data) -> CanonicalStateData:
        static_inv, point_index = self.get_static_from_two_face_data(poly_key, data)
        tri_nodes = data.triangle_vertices.detach().cpu().numpy().astype(np.int64)
        tri_face = data.triangle_face.detach().cpu().numpy().astype(np.int64)
        tri_pts_all = point_index[tri_nodes]
        face_locals = []
        for f_idx in range(static_inv.num_faces):
            mask = (tri_face == f_idx)
            tris_pt = tuple(sorted(tuple(sorted(row)) for row in tri_pts_all[mask].tolist()))
            face_locals.append(self.get_face_local(poly_key, static_inv, f_idx, tris_pt))
        return assemble_canonical_state(static_inv, face_locals)

    def build_from_restrictions(self, configuration, restrictions) -> CanonicalStateData:
        static_inv = self.get_static_from_configuration(configuration)
        l2p = static_inv.label_to_point
        face_locals = []
        for f_idx, (_labels, tris) in enumerate(restrictions):
            tris_pt = tuple(sorted(tuple(sorted((l2p[int(a)], l2p[int(b)], l2p[int(c)]))) for a, b, c in tris))
            face_locals.append(self.get_face_local(configuration, static_inv, f_idx, tris_pt))
        return assemble_canonical_state(static_inv, face_locals)

    def build_from_state(self, state) -> CanonicalStateData:
        from mdp.cy_state_record import two_face_restrictions

        restrictions = two_face_restrictions(state.configuration, state.simplices)
        return self.build_from_restrictions(state.configuration, restrictions)

    def build_parent_and_children_from_restrictions(
        self,
        configuration,
        parent_restrictions,
        mutations: list[tuple[int, tuple[tuple[int, int, int], ...]]],
    ) -> list[CanonicalStateData]:
        static_inv = self.get_static_from_configuration(configuration)
        l2p = static_inv.label_to_point
        parent_locals = []
        for f_idx, (_labels, tris) in enumerate(parent_restrictions):
            tris_pt = tuple(sorted(tuple(sorted((l2p[int(a)], l2p[int(b)], l2p[int(c)]))) for a, b, c in tris))
            parent_locals.append(self.get_face_local(configuration, static_inv, f_idx, tris_pt))

        pairings_t = torch.from_numpy(static_inv.pairings.astype(np.float32))
        pi_q_t = torch.from_numpy(static_inv.pi_q)
        q_basis_t = torch.from_numpy(static_inv.q_basis)
        m = static_inv.num_points
        n_fac = static_inv.num_facets
        h_dim = static_inv.h_dim

        p_tri_pts = [fg.tri_points for fg in parent_locals]
        p_tri_kap = [fg.tri_kappa for fg in parent_locals]
        p_tri_fac = [fg.tri_facets for fg in parent_locals]
        p_circ_pts = [fg.circuit_points for fg in parent_locals]
        p_circ_alp = [fg.circuit_alpha for fg in parent_locals]

        out = []
        for f_idx, new_tris_labels in mutations:
            f_idx = int(f_idx)
            tris_pt = tuple(sorted(tuple(sorted((l2p[int(a)], l2p[int(b)], l2p[int(c)]))) for a, b, c in new_tris_labels))
            fg = self.get_face_local(configuration, static_inv, f_idx, tris_pt)

            tp = list(p_tri_pts); tp[f_idx] = fg.tri_points
            tk = list(p_tri_kap); tk[f_idx] = fg.tri_kappa
            tf = list(p_tri_fac); tf[f_idx] = fg.tri_facets
            cp = list(p_circ_pts); cp[f_idx] = fg.circuit_points
            ca = list(p_circ_alp); ca[f_idx] = fg.circuit_alpha

            tri_pts_arr = np.concatenate(tp, axis=0)
            tri_kap_arr = np.concatenate(tk, axis=0)
            tri_fac_arr = np.concatenate(tf, axis=0)
            cp_ne = [x for x in cp if x.shape[0] > 0]
            if cp_ne:
                circ_pts_arr = np.concatenate(cp_ne, axis=0)
                circ_alp_arr = np.concatenate([x for x in ca if x.shape[0] > 0], axis=0)
            else:
                circ_pts_arr = np.zeros((0, 4), dtype=np.int64)
                circ_alp_arr = np.zeros((0, 4), dtype=np.float32)

            out.append(CanonicalStateData(
                pairings=pairings_t,
                pi_q=pi_q_t,
                q_basis=q_basis_t,
                tri_points=torch.from_numpy(tri_pts_arr),
                tri_kappa=torch.from_numpy(tri_kap_arr),
                tri_facets=torch.from_numpy(tri_fac_arr),
                circuit_points=torch.from_numpy(circ_pts_arr),
                circuit_alpha=torch.from_numpy(circ_alp_arr),
                num_points=m,
                num_facets=n_fac,
                h_dim=h_dim,
                num_triangles=int(tri_pts_arr.shape[0]),
                num_circuits=int(circ_pts_arr.shape[0]),
            ))
        return out


class CollatedCanonicalBatch:
    """Dense-masked + flat-simplicial GPU batch for CanonicalCYPairformer (zero padding leakage)."""

    __slots__ = (
        "observation_kind",
        "num_graphs",
        "max_points",
        "max_facets",
        "max_h",
        "num_points_per_graph",
        "num_facets_per_graph",
        "h_dim_per_graph",
        "num_triangles_per_graph",
        "num_circuits_per_graph",
        "pt_mask",
        "fac_mask",
        "pairings",
        "pi_q",
        "q_basis",
        "tri_batch",
        "tri_points",
        "tri_kappa",
        "tri_facets",
        "circuit_batch",
        "circuit_points",
        "circuit_alpha",
    )

    def __init__(self, **kwargs):
        self.observation_kind = "canonical_v3"
        for slot in self.__slots__:
            if slot != "observation_kind":
                setattr(self, slot, kwargs.get(slot))

    def to(self, device, non_blocking: bool = False) -> "CollatedCanonicalBatch":
        for slot in self.__slots__:
            if slot in ("observation_kind", "num_graphs", "max_points", "max_facets", "max_h"):
                continue
            val = getattr(self, slot)
            if isinstance(val, torch.Tensor):
                setattr(self, slot, val.to(device, non_blocking=non_blocking))
        return self


def pack_static_canonical(static_inv: CanonicalPolytopeStatic) -> dict:
    return {
        "pairings": torch.from_numpy(static_inv.pairings.astype(np.float32)),
        "pi_q": torch.from_numpy(static_inv.pi_q.copy()),
        "q_basis": torch.from_numpy(static_inv.q_basis.copy()),
        "num_points": int(static_inv.num_points),
        "num_facets": int(static_inv.num_facets),
        "h_dim": int(static_inv.h_dim),
    }


def pack_compact_canonical_state(data: CanonicalStateData, poly_id: int) -> dict:
    """Strip static polytope tensors for compact multi-state disk/RAM caches."""
    return {
        "poly_id": int(poly_id),
        "tri_points": data.tri_points.to(torch.int16),
        "tri_kappa": data.tri_kappa,
        "tri_facets": data.tri_facets.to(torch.int16),
        "circuit_points": data.circuit_points.to(torch.int16),
        "circuit_alpha": data.circuit_alpha,
        "num_points": int(data.num_points),
        "num_facets": int(data.num_facets),
        "h_dim": int(data.h_dim),
        "num_triangles": int(data.num_triangles),
        "num_circuits": int(data.num_circuits),
    }


def collate_canonical_states(graphs: list, static_by_poly: dict | None = None) -> CollatedCanonicalBatch:
    """Collate CanonicalStateData objects or compact dicts into a CollatedCanonicalBatch."""
    if not graphs:
        raise ValueError("Cannot collate an empty list of canonical states.")
    bsz = len(graphs)
    is_dict = isinstance(graphs[0], dict)

    ms = [int(g["num_points"] if is_dict else g.num_points) for g in graphs]
    nfs = [int(g["num_facets"] if is_dict else g.num_facets) for g in graphs]
    hs = [int(g["h_dim"] if is_dict else g.h_dim) for g in graphs]
    ts = [int(g["num_triangles"] if is_dict else g.num_triangles) for g in graphs]
    cs = [int(g["num_circuits"] if is_dict else g.num_circuits) for g in graphs]

    m_max = max(ms)
    nf_max = max(nfs)
    h_max = max(hs)

    pt_mask = torch.zeros((bsz, m_max), dtype=torch.bool)
    fac_mask = torch.zeros((bsz, nf_max), dtype=torch.bool)
    pairings = torch.zeros((bsz, m_max, nf_max), dtype=torch.float32)
    pi_q = torch.zeros((bsz, m_max, m_max), dtype=torch.float32)
    q_basis = torch.zeros((bsz, h_max, m_max), dtype=torch.float32)

    tri_b_parts, tri_p_parts, tri_k_parts, tri_f_parts = [], [], [], []
    circ_b_parts, circ_p_parts, circ_a_parts = [], [], []

    for b, g in enumerate(graphs):
        m = ms[b]
        nf = nfs[b]
        h = hs[b]
        pt_mask[b, :m] = True
        fac_mask[b, :nf] = True

        if is_dict:
            st = static_by_poly[int(g["poly_id"])] if static_by_poly is not None else g
            pairings[b, :m, :nf] = st["pairings"]
            pi_q[b, :m, :m] = st["pi_q"]
            q_basis[b, :h, :m] = st["q_basis"]
            tp = g["tri_points"].long()
            tk = g["tri_kappa"].float()
            tf = g["tri_facets"].long()
            cp = g["circuit_points"].long()
            ca = g["circuit_alpha"].float()
        else:
            pairings[b, :m, :nf] = g.pairings
            pi_q[b, :m, :m] = g.pi_q
            q_basis[b, :h, :m] = g.q_basis
            tp = g.tri_points.long()
            tk = g.tri_kappa.float()
            tf = g.tri_facets.long()
            cp = g.circuit_points.long()
            ca = g.circuit_alpha.float()

        if tp.size(0) > 0:
            tri_b_parts.append(torch.full((tp.size(0),), b, dtype=torch.long))
            tri_p_parts.append(tp)
            tri_k_parts.append(tk)
            tri_f_parts.append(tf)
        if cp.size(0) > 0:
            circ_b_parts.append(torch.full((cp.size(0),), b, dtype=torch.long))
            circ_p_parts.append(cp)
            circ_a_parts.append(ca)

    tri_batch = torch.cat(tri_b_parts, dim=0) if tri_b_parts else torch.zeros((0,), dtype=torch.long)
    tri_points = torch.cat(tri_p_parts, dim=0) if tri_p_parts else torch.zeros((0, 3), dtype=torch.long)
    tri_kappa = torch.cat(tri_k_parts, dim=0) if tri_k_parts else torch.zeros((0,), dtype=torch.float32)
    tri_facets = torch.cat(tri_f_parts, dim=0) if tri_f_parts else torch.zeros((0, 2), dtype=torch.long)

    circuit_batch = torch.cat(circ_b_parts, dim=0) if circ_b_parts else torch.zeros((0,), dtype=torch.long)
    circuit_points = torch.cat(circ_p_parts, dim=0) if circ_p_parts else torch.zeros((0, 4), dtype=torch.long)
    circuit_alpha = torch.cat(circ_a_parts, dim=0) if circ_a_parts else torch.zeros((0, 4), dtype=torch.float32)

    return CollatedCanonicalBatch(
        num_graphs=bsz,
        max_points=m_max,
        max_facets=nf_max,
        max_h=h_max,
        num_points_per_graph=torch.tensor(ms, dtype=torch.long),
        num_facets_per_graph=torch.tensor(nfs, dtype=torch.long),
        h_dim_per_graph=torch.tensor(hs, dtype=torch.long),
        num_triangles_per_graph=torch.tensor(ts, dtype=torch.long),
        num_circuits_per_graph=torch.tensor(cs, dtype=torch.long),
        pt_mask=pt_mask,
        fac_mask=fac_mask,
        pairings=pairings,
        pi_q=pi_q,
        q_basis=q_basis,
        tri_batch=tri_batch,
        tri_points=tri_points,
        tri_kappa=tri_kappa,
        tri_facets=tri_facets,
        circuit_batch=circuit_batch,
        circuit_points=circuit_points,
        circuit_alpha=circuit_alpha,
    )

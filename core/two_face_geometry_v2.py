"""Lossless GL(4,Z)-invariant 2-face geometry representation (v2) with incremental updates.

Key invariants over v1:
  1. Edge-level 1-face vs 2-face-interior classification, lattice length gcd(v_b - v_a),
     and exact 4-point local Mori circuit coefficients (alpha_a, alpha_b, alpha_c, alpha_d)
     for every interior triangulation edge in a 2-face.
  2. Explicit Primal-Dual bipartite graph connecting merged lattice points (M) and
     primitive integral facet normals (F) via pairing <u_F, v> <= 1, plus dual 1-face
     lattice length l(Theta*) for every ambient 2-face.
  3. Dynamic point and face statistics (flippable/concave edge counts, mean Mori charge,
     degree dispersion) and triangle-dual edges carrying the corresponding interior edge
     Mori circuit features.
  4. Fast incremental single-face builder: static polytope invariants and per-(face, tri)
     local edge/circuit caches are reused across single-face jump candidates.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
import torch
from torch_geometric.data import Data

from core.two_face_invariant_features import facet_normals, merge_points

NUM_POINT_FEATURES_V2 = 12
NUM_EDGE_FEATURES_V2 = 13
NUM_FACET_FEATURES_V2 = 5
NUM_PF_EDGE_FEATURES_V2 = 4
NUM_FACE_FEATURES_V2 = 8


def _signed_log1p(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


class StateV2Data(Data):
    """Batchable PyG graph for GL(4,Z)-invariant v2 state representation."""

    observation_kind = "two_face_v2"

    @property
    def num_faces(self):
        return self["num_faces"]

    @num_faces.setter
    def num_faces(self, value):
        self["num_faces"] = value

    def __inc__(self, key, value, *args, **kwargs):
        if key in ("point_edge_index", "triangle_points"):
            return int(self.num_points)
        if key == "pf_edge_index":
            return torch.tensor([[int(self.num_points)], [int(self.num_facets)]], dtype=torch.long)
        if key == "triangle_face":
            return int(self.num_faces)
        if key == "triangle_edge_index":
            return int(self.num_triangles)
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ("point_edge_index", "pf_edge_index", "triangle_edge_index"):
            return 1
        if key in ("point_x", "point_edge_attr", "facet_x", "pf_edge_attr",
                   "triangle_points", "triangle_face", "triangle_edge_attr", "face_x"):
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)


@dataclass(frozen=True)
class PolytopeStaticInvariants:
    """Static GL(4,Z)-invariant polytope geometry shared across all triangulations."""

    points_int: np.ndarray          # (M, 4) int64 merged lattice points
    facets: np.ndarray              # (F, 4) int64 primitive facet normals
    pairings: np.ndarray            # (M, F) int64 <u_F, v>
    point_static_inv: np.ndarray    # (M, 7) float32
    facet_static_inv: np.ndarray    # (F, 5) float32
    pf_edge_index: np.ndarray       # (2, E_pf) int64
    pf_edge_attr: np.ndarray        # (E_pf, 4) float32
    face_point_indices: tuple[tuple[int, ...], ...]   # per face: sorted merged point ids
    face_plane_axes: tuple[tuple[int, int], ...]      # per face: injective (p, q) projection axes
    face_static_inv: np.ndarray     # (num_faces, 3) float32: [n_pts, n_int_pts, dual_1face_len]
    label_to_point: dict[int, int]  # ambient label -> merged point index (when built from configuration)

    @property
    def num_points(self) -> int:
        return int(self.points_int.shape[0])

    @property
    def num_facets(self) -> int:
        return int(self.facets.shape[0])

    @property
    def num_faces(self) -> int:
        return len(self.face_point_indices)


@dataclass(frozen=True)
class FaceLocalGeometry:
    """Cached triangulation-dependent local geometry for one 2-face."""

    triangles_pt: np.ndarray        # (T_f, 3) int64 sorted merged point triples
    edges_pt: np.ndarray            # (E_f, 2) int64 sorted point pairs (u < v)
    edge_attr: np.ndarray           # (E_f, 13) float32
    dual_edge_index: np.ndarray     # (2, E_dual_f) int64 local triangle ids [0, T_f)
    dual_edge_attr: np.ndarray      # (E_dual_f, 13) float32
    point_ids: np.ndarray           # (M_f,) int64 distinct merged points in this face
    point_deg: np.ndarray           # (M_f,) float32
    point_tri_cnt: np.ndarray       # (M_f,) float32
    point_int_edges: np.ndarray     # (M_f,) float32
    point_flip_edges: np.ndarray    # (M_f,) float32
    point_conc_edges: np.ndarray    # (M_f,) float32
    face_dynamic_stats: np.ndarray  # (5,) float32


def _choose_plane_axes(points_int: np.ndarray, face_pts: tuple[int, ...]) -> tuple[int, int]:
    """Pick coordinate pair (p, q) with maximum 2D area span on the 2-face."""
    coords = points_int[list(face_pts)]
    v0 = coords[0]
    rel = coords[1:] - v0
    best_axes = (0, 1)
    best_score = -1
    for p, q in combinations(range(4), 2):
        proj = rel[:, [p, q]]
        # Check cross products against first non-zero vector
        norms = np.abs(proj[:, 0]) + np.abs(proj[:, 1])
        nz = np.nonzero(norms > 0)[0]
        if len(nz) == 0:
            continue
        r0 = proj[nz[0]]
        areas = np.abs(r0[0] * proj[:, 1] - r0[1] * proj[:, 0])
        score = int(areas.max())
        if score > best_score:
            best_score = score
            best_axes = (p, q)
    if best_score <= 0:
        raise ValueError(f"2-face points {face_pts} appear collinear in all 2D projections.")
    return best_axes


def build_static_invariants_from_points(
    points_int: np.ndarray,
    face_point_lists: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    label_to_point: dict[int, int] | None = None,
) -> PolytopeStaticInvariants:
    """Compute static GL(4,Z)-invariant polytope geometry from merged points & face point-sets."""
    points_int = np.asarray(points_int, dtype=np.int64)
    num_points = int(points_int.shape[0])
    num_faces = len(face_point_lists)
    facets = facet_normals(points_int)
    num_facets = int(facets.shape[0])
    pairings = points_int @ facets.T  # (M, F)

    faces_per_point = np.zeros(num_points, dtype=np.int64)
    norm_faces = []
    for fpts in face_point_lists:
        uniq = tuple(sorted(set(int(p) for p in fpts)))
        norm_faces.append(uniq)
        for p in uniq:
            faces_per_point[p] += 1

    pair_m1 = (pairings == -1).sum(axis=1)
    pair_0 = (pairings == 0).sum(axis=1)
    pair_1 = (pairings == 1).sum(axis=1)
    pair_2 = (pairings == 2).sum(axis=1)
    pair_ge3 = (pairings >= 3).sum(axis=1)
    code = np.where(pair_m1 >= 4, 1.0, np.where(pair_m1 == 3, 0.0, -1.0))
    point_static_inv = np.stack([
        np.log1p(faces_per_point),
        np.log1p(pair_m1), np.log1p(pair_0), np.log1p(pair_1), np.log1p(pair_2), np.log1p(pair_ge3),
        code,
    ], axis=1).astype(np.float32)

    facet_static_inv = np.stack([
        np.log1p((pairings == -1).sum(axis=0)),
        np.log1p((pairings == 0).sum(axis=0)),
        np.log1p((pairings == 1).sum(axis=0)),
        np.log1p((pairings == 2).sum(axis=0)),
        np.log1p((pairings >= 3).sum(axis=0)),
    ], axis=1).astype(np.float32)

    # Primal-dual bipartite edges for <u_F, v> <= 1 (covers all incident, adjacent, distance-1 pairs)
    pt_idx, fac_idx = np.nonzero(pairings <= 1)
    if len(pt_idx) == 0:
        pt_idx, fac_idx = np.nonzero(pairings >= -1)
    pvals = pairings[pt_idx, fac_idx]
    pf_edge_index = np.stack([pt_idx, fac_idx], axis=0).astype(np.int64)
    pf_edge_attr = np.stack([
        (pvals == -1).astype(np.float32),
        (pvals == 0).astype(np.float32),
        (pvals == 1).astype(np.float32),
        np.log1p(np.maximum(pvals + 1, 0)).astype(np.float32),
    ], axis=1)

    # Per-face static invariants + injective 2D projection axes
    face_plane_axes = []
    face_static = []
    for uniq in norm_faces:
        face_plane_axes.append(_choose_plane_axes(points_int, uniq))
        n_pts = len(uniq)
        n_int = sum(1 for p in uniq if faces_per_point[p] == 1)
        inc_facets = np.nonzero((pairings[list(uniq)] == -1).all(axis=0))[0]
        if len(inc_facets) == 2:
            l_dual = int(np.gcd.reduce(np.abs(facets[inc_facets[0]] - facets[inc_facets[1]])))
        elif len(inc_facets) > 2:
            l_dual = max(
                int(np.gcd.reduce(np.abs(facets[a] - facets[b])))
                for a, b in combinations(inc_facets.tolist(), 2)
            )
        else:
            l_dual = 0
        face_static.append([n_pts, n_int, l_dual])

    return PolytopeStaticInvariants(
        points_int=points_int,
        facets=facets,
        pairings=pairings,
        point_static_inv=point_static_inv,
        facet_static_inv=facet_static_inv,
        pf_edge_index=pf_edge_index,
        pf_edge_attr=pf_edge_attr,
        face_point_indices=tuple(norm_faces),
        face_plane_axes=tuple(face_plane_axes),
        face_static_inv=np.asarray(face_static, dtype=np.float32),
        label_to_point=dict(label_to_point or {}),
    )


def compute_face_local_geometry(
    static_inv: PolytopeStaticInvariants,
    face_idx: int,
    triangles_pt: tuple[tuple[int, int, int], ...],
) -> FaceLocalGeometry:
    """Compute exact edge Mori circuits and local point/face/dual-triangle geometry for one 2-face."""
    tri_arr = np.asarray(triangles_pt, dtype=np.int64).reshape(-1, 3)
    if tri_arr.shape[0] == 0:
        raise ValueError(f"Face {face_idx} has zero triangles.")
    p_ax, q_ax = static_inv.face_plane_axes[face_idx]
    pts = static_inv.points_int
    pairings = static_inv.pairings

    # Map unordered edge (u < v) -> list of (tri_local_id, opposite_point)
    edge_inc: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for tid, (a, b, c) in enumerate(tri_arr.tolist()):
        edge_inc.setdefault((a, b) if a < b else (b, a), []).append((tid, c))
        edge_inc.setdefault((a, c) if a < c else (c, a), []).append((tid, b))
        edge_inc.setdefault((b, c) if b < c else (c, b), []).append((tid, a))

    edges_sorted = sorted(edge_inc.keys())
    num_edges = len(edges_sorted)
    edge_attr = np.zeros((num_edges, NUM_EDGE_FEATURES_V2), dtype=np.float32)

    dual_src, dual_dst, dual_attr = [], [], []
    # Local point accumulators keyed by merged point id
    f_pts = static_inv.face_point_indices[face_idx]
    pt_to_local = {p: idx for idx, p in enumerate(f_pts)}
    m_f = len(f_pts)
    pt_deg = np.zeros(m_f, dtype=np.float32)
    pt_tri_cnt = np.zeros(m_f, dtype=np.float32)
    pt_int_e = np.zeros(m_f, dtype=np.float32)
    pt_flip_e = np.zeros(m_f, dtype=np.float32)
    pt_conc_e = np.zeros(m_f, dtype=np.float32)

    for a, b, c in tri_arr.tolist():
        pt_tri_cnt[pt_to_local[a]] += 1.0
        pt_tri_cnt[pt_to_local[b]] += 1.0
        pt_tri_cnt[pt_to_local[c]] += 1.0

    n_int_edges = 0
    n_flippable = 0
    charge_sum = 0.0

    for eid, (a, b) in enumerate(edges_sorted):
        pt_deg[pt_to_local[a]] += 1.0
        pt_deg[pt_to_local[b]] += 1.0
        shared_fac = int(((pairings[a] == -1) & (pairings[b] == -1)).sum())
        lat_len = int(np.gcd.reduce(np.abs(pts[b] - pts[a])))
        inc = edge_inc[(a, b)]
        if len(inc) > 2:
            raise ValueError(f"Non-manifold triangle edge {(a, b)} in 2-face {face_idx}.")
        feat = np.zeros(NUM_EDGE_FEATURES_V2, dtype=np.float32)
        feat[0] = math.log1p(shared_fac)
        feat[1] = math.log1p(lat_len)
        feat[2] = 0.0  # multi_face_edge flag filled at assembly if needed; interior is always 1 face

        if len(inc) == 2:
            n_int_edges += 1
            (t1, c), (t2, d) = inc[0], inc[1]
            la, lb = pt_to_local[a], pt_to_local[b]
            pt_int_e[la] += 1.0
            pt_int_e[lb] += 1.0

            va_p, va_q = int(pts[a, p_ax]), int(pts[a, q_ax])
            vb_p, vb_q = int(pts[b, p_ax]), int(pts[b, q_ax])
            vc_p, vc_q = int(pts[c, p_ax]), int(pts[c, q_ax])
            vd_p, vd_q = int(pts[d, p_ax]), int(pts[d, q_ax])

            # 2D signed area det([y - x, z - x])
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

            is_flip = float(alpha_a < 0 and alpha_b < 0)
            is_col = float((alpha_a == 0) or (alpha_b == 0))
            is_conc = float((alpha_a > 0) or (alpha_b > 0))
            if is_flip:
                n_flippable += 1
                pt_flip_e[la] += 1.0
                pt_flip_e[lb] += 1.0
            if is_conc:
                pt_conc_e[la] += 1.0
                pt_conc_e[lb] += 1.0

            abs_sum = abs(alpha_a) + abs(alpha_b) + abs(alpha_c) + abs(alpha_d)
            charge_sum += float(abs_sum)

            raw_vals = np.array([
                min(alpha_a, alpha_b), max(alpha_a, alpha_b),
                min(alpha_c, alpha_d), max(alpha_c, alpha_d),
                alpha_c + alpha_d,
            ], dtype=np.float32)
            feat[3] = 1.0
            feat[4] = is_flip
            feat[5] = is_col
            feat[6] = is_conc
            feat[7:12] = _signed_log1p(raw_vals)
            feat[12] = math.log1p(abs_sum)

            dual_src.extend((t1, t2))
            dual_dst.extend((t2, t1))
            dual_attr.extend((feat, feat))

        edge_attr[eid] = feat

    n_pts_f, n_int_pts_f, l_dual_f = static_inv.face_static_inv[face_idx].tolist()
    frac_flip = float(n_flippable / max(n_int_edges, 1))
    mean_charge = float(math.log1p(charge_sum / max(n_int_edges, 1)))
    face_dyn = np.array([
        math.log1p(n_pts_f),
        math.log1p(tri_arr.shape[0]),
        math.log1p(n_int_pts_f),
        math.log1p(l_dual_f),
        frac_flip,
        mean_charge,
        float(math.log1p(pt_deg.max())) if m_f else 0.0,
        float(pt_deg.std()) if m_f else 0.0,
    ], dtype=np.float32)

    dual_idx = (np.asarray([dual_src, dual_dst], dtype=np.int64) if dual_src
                else np.zeros((2, 0), dtype=np.int64))
    dual_attr_arr = (np.asarray(dual_attr, dtype=np.float32) if dual_attr
                     else np.zeros((0, NUM_EDGE_FEATURES_V2), dtype=np.float32))
    return FaceLocalGeometry(
        triangles_pt=tri_arr,
        edges_pt=np.asarray(edges_sorted, dtype=np.int64).reshape(-1, 2),
        edge_attr=edge_attr,
        dual_edge_index=dual_idx,
        dual_edge_attr=dual_attr_arr,
        point_ids=np.asarray(f_pts, dtype=np.int64),
        point_deg=pt_deg,
        point_tri_cnt=pt_tri_cnt,
        point_int_edges=pt_int_e,
        point_flip_edges=pt_flip_e,
        point_conc_edges=pt_conc_e,
        face_dynamic_stats=face_dyn,
    )


def assemble_state_v2(
    static_inv: PolytopeStaticInvariants,
    face_geoms: list[FaceLocalGeometry] | tuple[FaceLocalGeometry, ...],
) -> StateV2Data:
    """Assemble a complete StateV2Data from static polytope invariants and per-face geometries."""
    m = static_inv.num_points
    pt_deg = np.zeros(m, dtype=np.float32)
    pt_tri = np.zeros(m, dtype=np.float32)
    pt_int_e = np.zeros(m, dtype=np.float32)
    pt_flip_e = np.zeros(m, dtype=np.float32)
    pt_conc_e = np.zeros(m, dtype=np.float32)

    # Deduplicate boundary 1-face edges shared across 2-faces cleanly.
    merged_edges: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
    tri_parts, tri_faces, dual_parts, dual_attr_parts, face_x_rows = [], [], [], [], []
    tri_offset = 0

    for f_idx, fg in enumerate(face_geoms):
        pids = fg.point_ids
        pt_deg[pids] += fg.point_deg
        pt_tri[pids] += fg.point_tri_cnt
        pt_int_e[pids] += fg.point_int_edges
        pt_flip_e[pids] += fg.point_flip_edges
        pt_conc_e[pids] += fg.point_conc_edges

        t_cnt = fg.triangles_pt.shape[0]
        tri_parts.append(fg.triangles_pt)
        tri_faces.append(np.full(t_cnt, f_idx, dtype=np.int64))
        if fg.dual_edge_index.shape[1] > 0:
            dual_parts.append(fg.dual_edge_index + tri_offset)
            dual_attr_parts.append(fg.dual_edge_attr)
        tri_offset += t_cnt
        face_x_rows.append(fg.face_dynamic_stats)

        for (u, v), attr in zip(fg.edges_pt.tolist(), fg.edge_attr):
            key = (u, v)
            prev = merged_edges.get(key)
            if prev is None:
                merged_edges[key] = (attr, 1)
            else:
                # Boundary edge shared across multiple 2-faces: attr is static (shared_facets, lat_len, 0s)
                merged_edges[key] = (prev[0], prev[1] + 1)

    # Unique edge count adjustment: boundary edges shared across k faces inflated pt_deg by (k - 1)
    # Recompute exact merged-graph degree from merged_edges so point degree is strictly unique-edge degree.
    pt_deg_unique = np.zeros(m, dtype=np.float32)
    e_src, e_dst, e_attr = [], [], []
    for (u, v), (attr, mult) in sorted(merged_edges.items()):
        pt_deg_unique[u] += 1.0
        pt_deg_unique[v] += 1.0
        row = attr.copy()
        if mult > 1:
            row[2] = math.log1p(mult)
        e_src.extend((u, v))
        e_dst.extend((v, u))
        e_attr.extend((row, row))

    point_dyn = np.stack([
        np.log1p(pt_deg_unique),
        np.log1p(pt_tri),
        np.log1p(pt_int_e),
        np.log1p(pt_flip_e),
        np.log1p(pt_conc_e),
    ], axis=1).astype(np.float32)
    point_x = np.concatenate([static_inv.point_static_inv, point_dyn], axis=1)

    point_edge_index = (np.asarray([e_src, e_dst], dtype=np.int64) if e_src
                        else np.zeros((2, 0), dtype=np.int64))
    point_edge_attr = (np.asarray(e_attr, dtype=np.float32) if e_attr
                       else np.zeros((0, NUM_EDGE_FEATURES_V2), dtype=np.float32))
    dual_edge_index = (np.concatenate(dual_parts, axis=1) if dual_parts
                       else np.zeros((2, 0), dtype=np.int64))
    dual_edge_attr = (np.concatenate(dual_attr_parts, axis=0) if dual_attr_parts
                      else np.zeros((0, NUM_EDGE_FEATURES_V2), dtype=np.float32))

    return StateV2Data(
        point_x=torch.from_numpy(point_x),
        point_edge_index=torch.from_numpy(point_edge_index),
        point_edge_attr=torch.from_numpy(point_edge_attr),
        facet_x=torch.from_numpy(static_inv.facet_static_inv.copy()),
        pf_edge_index=torch.from_numpy(static_inv.pf_edge_index.copy()),
        pf_edge_attr=torch.from_numpy(static_inv.pf_edge_attr.copy()),
        triangle_points=torch.from_numpy(np.concatenate(tri_parts, axis=0)),
        triangle_face=torch.from_numpy(np.concatenate(tri_faces, axis=0)),
        triangle_edge_index=torch.from_numpy(dual_edge_index),
        triangle_edge_attr=torch.from_numpy(dual_edge_attr),
        face_x=torch.from_numpy(np.asarray(face_x_rows, dtype=np.float32)),
        num_points=m,
        num_facets=static_inv.num_facets,
        num_faces=static_inv.num_faces,
        num_triangles=tri_offset,
    )


class StateV2Builder:
    """Thread/process-local cached builder for StateV2Data supporting fast single-face mutations."""

    def __init__(self, max_polytopes: int = 256, max_face_entries: int = 100_000):
        self._static_cache: OrderedDict[tuple, PolytopeStaticInvariants] = OrderedDict()
        self._face_cache: OrderedDict[tuple, FaceLocalGeometry] = OrderedDict()
        self._max_polytopes = int(max_polytopes)
        self._max_face_entries = int(max_face_entries)

    def get_static_from_two_face_data(self, poly_key, data) -> tuple[PolytopeStaticInvariants, np.ndarray]:
        """Build or fetch static invariants from a TwoFaceData / InvariantTwoFaceData object."""
        coords = np.rint(data.x.detach().cpu().double().numpy()).astype(np.int64)
        point_index, unique_pts = merge_points(coords)
        cached = self._static_cache.get(poly_key)
        if cached is not None:
            self._static_cache.move_to_end(poly_key)
            return cached, point_index
        node_face = data.node_face.detach().cpu().numpy().astype(np.int64)
        num_faces = int(data.num_faces)
        face_pts = [tuple(sorted(set(point_index[node_face == f].tolist()))) for f in range(num_faces)]
        static_inv = build_static_invariants_from_points(unique_pts, face_pts)
        self._static_cache[poly_key] = static_inv
        if len(self._static_cache) > self._max_polytopes:
            self._static_cache.popitem(last=False)
        return static_inv, point_index

    def get_static_from_configuration(self, configuration) -> PolytopeStaticInvariants:
        """Build or fetch static invariants from a CYPointConfiguration (canonical two_face_labels order)."""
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
        label_to_point = {}
        for lbl, pid in zip(ordered_labels, point_index.tolist()):
            label_to_point[lbl] = int(pid)
        face_pts = [tuple(sorted({label_to_point[int(lbl)] for lbl in labels})) for labels in canonical_faces]
        static_inv = build_static_invariants_from_points(unique_pts, face_pts, label_to_point=label_to_point)
        self._static_cache[configuration] = static_inv
        if len(self._static_cache) > self._max_polytopes:
            self._static_cache.popitem(last=False)
        return static_inv

    def get_face_geom(self, poly_key, static_inv: PolytopeStaticInvariants,
                      face_idx: int, triangles_pt: tuple[tuple[int, int, int], ...]) -> FaceLocalGeometry:
        key = (poly_key, face_idx, triangles_pt)
        cached = self._face_cache.get(key)
        if cached is not None:
            self._face_cache.move_to_end(key)
            return cached
        fg = compute_face_local_geometry(static_inv, face_idx, triangles_pt)
        self._face_cache[key] = fg
        if len(self._face_cache) > self._max_face_entries:
            self._face_cache.popitem(last=False)
        return fg

    def build_from_restrictions(self, configuration, restrictions) -> StateV2Data:
        static_inv = self.get_static_from_configuration(configuration)
        l2p = static_inv.label_to_point
        face_geoms = []
        for f_idx, (_labels, tris) in enumerate(restrictions):
            tris_pt = tuple(sorted(tuple(sorted((l2p[int(a)], l2p[int(b)], l2p[int(c)]))) for a, b, c in tris))
            face_geoms.append(self.get_face_geom(configuration, static_inv, f_idx, tris_pt))
        return assemble_state_v2(static_inv, face_geoms)

    def build_from_state(self, state) -> StateV2Data:
        from mdp.cy_state_record import two_face_restrictions

        restrictions = two_face_restrictions(state.configuration, state.simplices)
        return self.build_from_restrictions(state.configuration, restrictions)

    def build_parent_and_children_from_restrictions(
        self,
        configuration,
        parent_restrictions,
        mutations: list[tuple[int, tuple[tuple[int, int, int], ...]]],
    ) -> list[StateV2Data]:
        """Build StateV2Data for many single-face mutations of a parent using label-space face triangles."""
        static_inv = self.get_static_from_configuration(configuration)
        l2p = static_inv.label_to_point
        parent_geoms = []
        for f_idx, (_labels, tris) in enumerate(parent_restrictions):
            tris_pt = tuple(sorted(tuple(sorted((l2p[int(a)], l2p[int(b)], l2p[int(c)]))) for a, b, c in tris))
            parent_geoms.append(self.get_face_geom(configuration, static_inv, f_idx, tris_pt))

        # Precompute additive parent totals & boundary edges so single-face swaps avoid O(F) dict rebuilds
        m = static_inv.num_points
        num_faces = static_inv.num_faces
        p_pt_tri = np.zeros(m, dtype=np.float32)
        p_pt_int = np.zeros(m, dtype=np.float32)
        p_pt_flip = np.zeros(m, dtype=np.float32)
        p_pt_conc = np.zeros(m, dtype=np.float32)
        merged_bnd: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
        parent_int_edges = []
        parent_int_attrs = []
        parent_bnd_keys = []
        parent_tri_parts = []
        parent_tri_faces = []
        parent_dual_parts = []
        parent_dual_attrs = []
        parent_face_x = []
        for f_idx, fg in enumerate(parent_geoms):
            pids = fg.point_ids
            p_pt_tri[pids] += fg.point_tri_cnt
            p_pt_int[pids] += fg.point_int_edges
            p_pt_flip[pids] += fg.point_flip_edges
            p_pt_conc[pids] += fg.point_conc_edges
            int_mask = fg.edge_attr[:, 3] == 1.0
            parent_int_edges.append(fg.edges_pt[int_mask])
            parent_int_attrs.append(fg.edge_attr[int_mask])
            bnd_edges = fg.edges_pt[~int_mask]
            bnd_attrs = fg.edge_attr[~int_mask]
            parent_bnd_keys.append(bnd_edges.tobytes())
            for (u, v), attr in zip(bnd_edges.tolist(), bnd_attrs):
                prev = merged_bnd.get((u, v))
                merged_bnd[(u, v)] = (attr, 1) if prev is None else (prev[0], prev[1] + 1)
            parent_tri_parts.append(fg.triangles_pt)
            parent_tri_faces.append(np.full(fg.triangles_pt.shape[0], f_idx, dtype=np.int64))
            parent_dual_parts.append(fg.dual_edge_index)
            parent_dual_attrs.append(fg.dual_edge_attr)
            parent_face_x.append(fg.face_dynamic_stats)

        bnd_deg = np.zeros(m, dtype=np.float32)
        bnd_src, bnd_dst, bnd_attr_rows = [], [], []
        for (u, v), (attr, mult) in sorted(merged_bnd.items()):
            bnd_deg[u] += 1.0
            bnd_deg[v] += 1.0
            row = attr.copy()
            if mult > 1:
                row[2] = math.log1p(mult)
            bnd_src.extend((u, v))
            bnd_dst.extend((v, u))
            bnd_attr_rows.extend((row, row))
        bnd_edge_index = (np.asarray([bnd_src, bnd_dst], dtype=np.int64) if bnd_src
                          else np.zeros((2, 0), dtype=np.int64))
        bnd_edge_attr = (np.asarray(bnd_attr_rows, dtype=np.float32) if bnd_attr_rows
                         else np.zeros((0, NUM_EDGE_FEATURES_V2), dtype=np.float32))
        bnd_deg_with_int = bnd_deg.copy()
        for ie in parent_int_edges:
            if len(ie) > 0:
                np.add.at(bnd_deg_with_int, ie[:, 0], 1.0)
                np.add.at(bnd_deg_with_int, ie[:, 1], 1.0)

        facet_x_t = torch.from_numpy(static_inv.facet_static_inv)
        pf_idx_t = torch.from_numpy(static_inv.pf_edge_index)
        pf_attr_t = torch.from_numpy(static_inv.pf_edge_attr)

        out = []
        for f_idx, new_tris_labels in mutations:
            f_idx = int(f_idx)
            tris_pt = tuple(sorted(tuple(sorted((l2p[int(a)], l2p[int(b)], l2p[int(c)]))) for a, b, c in new_tris_labels))
            fg = self.get_face_geom(configuration, static_inv, f_idx, tris_pt)
            p_fg = parent_geoms[f_idx]
            c_int_mask = fg.edge_attr[:, 3] == 1.0
            c_bnd_edges = fg.edges_pt[~c_int_mask]
            if c_bnd_edges.tobytes() != parent_bnd_keys[f_idx]:
                child_geoms = list(parent_geoms)
                child_geoms[f_idx] = fg
                out.append(assemble_state_v2(static_inv, child_geoms))
                continue

            pids = fg.point_ids
            pt_tri = p_pt_tri.copy()
            pt_int = p_pt_int.copy()
            pt_flip = p_pt_flip.copy()
            pt_conc = p_pt_conc.copy()
            pt_deg = bnd_deg_with_int.copy()
            pt_tri[pids] += fg.point_tri_cnt - p_fg.point_tri_cnt
            pt_int[pids] += fg.point_int_edges - p_fg.point_int_edges
            pt_flip[pids] += fg.point_flip_edges - p_fg.point_flip_edges
            pt_conc[pids] += fg.point_conc_edges - p_fg.point_conc_edges

            old_ie = parent_int_edges[f_idx]
            if len(old_ie) > 0:
                np.add.at(pt_deg, old_ie[:, 0], -1.0)
                np.add.at(pt_deg, old_ie[:, 1], -1.0)
            new_ie = fg.edges_pt[c_int_mask]
            if len(new_ie) > 0:
                np.add.at(pt_deg, new_ie[:, 0], 1.0)
                np.add.at(pt_deg, new_ie[:, 1], 1.0)

            point_dyn = np.stack([
                np.log1p(pt_deg), np.log1p(pt_tri), np.log1p(pt_int),
                np.log1p(pt_flip), np.log1p(pt_conc),
            ], axis=1).astype(np.float32)
            point_x = np.concatenate([static_inv.point_static_inv, point_dyn], axis=1)

            int_e_parts = list(parent_int_edges)
            int_e_parts[f_idx] = new_ie
            int_a_parts = list(parent_int_attrs)
            int_a_parts[f_idx] = fg.edge_attr[c_int_mask]
            all_ie = np.concatenate(int_e_parts, axis=0)
            all_ia = np.concatenate(int_a_parts, axis=0)
            if len(all_ie) > 0:
                ie_bi = np.concatenate([all_ie.T, all_ie[:, ::-1].T], axis=1)
                ia_bi = np.concatenate([all_ia, all_ia], axis=0)
                point_edge_index = np.concatenate([bnd_edge_index, ie_bi], axis=1)
                point_edge_attr = np.concatenate([bnd_edge_attr, ia_bi], axis=0)
            else:
                point_edge_index = bnd_edge_index
                point_edge_attr = bnd_edge_attr

            tri_parts = list(parent_tri_parts)
            tri_parts[f_idx] = fg.triangles_pt
            tri_faces = list(parent_tri_faces)
            tri_faces[f_idx] = np.full(fg.triangles_pt.shape[0], f_idx, dtype=np.int64)
            face_x_rows = list(parent_face_x)
            face_x_rows[f_idx] = fg.face_dynamic_stats

            tri_offset = 0
            dual_parts, dual_attrs = [], []
            for j in range(num_faces):
                d_idx = fg.dual_edge_index if j == f_idx else parent_dual_parts[j]
                if d_idx.shape[1] > 0:
                    dual_parts.append(d_idx + tri_offset)
                    dual_attrs.append(fg.dual_edge_attr if j == f_idx else parent_dual_attrs[j])
                tri_offset += tri_parts[j].shape[0]
            dual_edge_index = np.concatenate(dual_parts, axis=1) if dual_parts else np.zeros((2, 0), dtype=np.int64)
            dual_edge_attr = np.concatenate(dual_attrs, axis=0) if dual_attrs else np.zeros((0, NUM_EDGE_FEATURES_V2), dtype=np.float32)

            out.append(StateV2Data(
                point_x=torch.from_numpy(point_x),
                point_edge_index=torch.from_numpy(point_edge_index),
                point_edge_attr=torch.from_numpy(point_edge_attr),
                facet_x=facet_x_t,
                pf_edge_index=pf_idx_t,
                pf_edge_attr=pf_attr_t,
                triangle_points=torch.from_numpy(np.concatenate(tri_parts, axis=0)),
                triangle_face=torch.from_numpy(np.concatenate(tri_faces, axis=0)),
                triangle_edge_index=torch.from_numpy(dual_edge_index),
                triangle_edge_attr=torch.from_numpy(dual_edge_attr),
                face_x=torch.from_numpy(np.asarray(face_x_rows, dtype=np.float32)),
                num_points=m,
                num_facets=static_inv.num_facets,
                num_faces=num_faces,
                num_triangles=tri_offset,
            ))
        return out

    def build_from_two_face_data(self, poly_key, data) -> StateV2Data:
        """Build StateV2Data from an existing TwoFaceData / InvariantTwoFaceData object."""
        static_inv, point_index = self.get_static_from_two_face_data(poly_key, data)
        tri_nodes = data.triangle_vertices.detach().cpu().numpy().astype(np.int64)
        tri_face = data.triangle_face.detach().cpu().numpy().astype(np.int64)
        tri_pts_all = point_index[tri_nodes]
        face_geoms = []
        for f_idx in range(static_inv.num_faces):
            mask = (tri_face == f_idx)
            tris_pt = tuple(sorted(tuple(sorted(row)) for row in tri_pts_all[mask].tolist()))
            face_geoms.append(self.get_face_geom(poly_key, static_inv, f_idx, tris_pt))
        return assemble_state_v2(static_inv, face_geoms)


class CollatedV2Batch:
    """Lightweight PyG-compatible batch container avoiding Batch.from_data_list Python overhead."""

    __slots__ = (
        "observation_kind",
        "num_graphs",
        "num_points",
        "num_points_per_graph",
        "num_facets",
        "num_faces",
        "num_triangles",
        "point_x",
        "point_edge_index",
        "point_edge_attr",
        "facet_x",
        "pf_edge_index",
        "pf_edge_attr",
        "triangle_points",
        "triangle_face",
        "triangle_edge_index",
        "triangle_edge_attr",
        "face_x",
        "v1_point_x_inv",
        "v1_face_x_inv",
    )

    def __init__(self, **kwargs):
        self.observation_kind = "two_face_v2"
        for slot in self.__slots__:
            if slot != "observation_kind":
                setattr(self, slot, kwargs.get(slot))

    def to(self, device, non_blocking: bool = False) -> "CollatedV2Batch":
        for slot in self.__slots__:
            if slot in ("observation_kind", "num_graphs", "num_points", "num_triangles"):
                continue
            val = getattr(self, slot)
            if isinstance(val, torch.Tensor):
                setattr(self, slot, val.to(device, non_blocking=non_blocking))
        return self


def pack_compact_v2_state(data: StateV2Data, poly_id: int) -> dict:
    """Strip static polytope tensors (facet_x, pf_edge_*) so multi-state caches avoid duplication."""
    out = {
        "poly_id": int(poly_id),
        "point_x": data.point_x,
        "point_edge_index": data.point_edge_index,
        "point_edge_attr": data.point_edge_attr,
        "triangle_points": data.triangle_points,
        "triangle_face": data.triangle_face,
        "triangle_edge_index": data.triangle_edge_index,
        "triangle_edge_attr": data.triangle_edge_attr,
        "face_x": data.face_x,
        "num_points": int(data.num_points),
        "num_facets": int(data.num_facets),
        "num_faces": int(data.num_faces),
        "num_triangles": int(data.num_triangles),
    }
    if hasattr(data, "v1_point_x_inv") and data.v1_point_x_inv is not None:
        out["v1_point_x_inv"] = data.v1_point_x_inv
    if hasattr(data, "v1_face_x_inv") and data.v1_face_x_inv is not None:
        out["v1_face_x_inv"] = data.v1_face_x_inv
    return out


def collate_v2_states(graphs: list, static_by_poly: dict | None = None) -> CollatedV2Batch:
    """Fast pure-PyTorch collator for StateV2Data objects or compact state dicts."""
    if not graphs:
        raise ValueError("Cannot collate an empty list of states.")
    pt_xs, pe_idxs, pe_attrs = [], [], []
    fac_xs, pf_idxs, pf_attrs = [], [], []
    tri_pts, tri_faces, te_idxs, te_attrs, face_xs = [], [], [], [], []
    v1_pts, v1_faces = [], []
    num_points_list, num_faces_list, num_facets_list = [], [], []

    pt_off = 0
    fac_off = 0
    face_off = 0
    tri_off = 0
    has_v1 = False

    first = graphs[0]
    if isinstance(first, dict):
        has_v1 = ("v1_point_x_inv" in first and first["v1_point_x_inv"] is not None)
        for g in graphs:
            m = int(g["num_points"])
            n_fac = int(g["num_facets"])
            n_face = int(g["num_faces"])
            n_tri = int(g["num_triangles"])
            st = static_by_poly[int(g["poly_id"])] if static_by_poly is not None else g

            pt_xs.append(g["point_x"])
            pe_idxs.append(g["point_edge_index"] + pt_off)
            pe_attrs.append(g["point_edge_attr"])
            fac_xs.append(st["facet_x"])
            pf_i = st["pf_edge_index"]
            if pf_i.numel() > 0:
                pf_offset = pf_i.new_tensor([[pt_off], [fac_off]])
                pf_idxs.append(pf_i + pf_offset)
            else:
                pf_idxs.append(pf_i)
            pf_attrs.append(st["pf_edge_attr"])
            tri_pts.append(g["triangle_points"] + pt_off)
            tri_faces.append(g["triangle_face"] + face_off)
            te_idxs.append(g["triangle_edge_index"] + tri_off)
            te_attrs.append(g["triangle_edge_attr"])
            face_xs.append(g["face_x"])
            if has_v1:
                v1_pts.append(g["v1_point_x_inv"])
                v1_faces.append(g["v1_face_x_inv"])

            num_points_list.append(m)
            num_faces_list.append(n_face)
            num_facets_list.append(n_fac)
            pt_off += m
            fac_off += n_fac
            face_off += n_face
            tri_off += n_tri
    else:
        has_v1 = hasattr(first, "v1_point_x_inv") and first.v1_point_x_inv is not None
        for g in graphs:
            m = int(g.num_points)
            n_fac = int(g.num_facets)
            n_face = int(g.num_faces)
            n_tri = int(g.num_triangles)

            pt_xs.append(g.point_x)
            pe_idxs.append(g.point_edge_index + pt_off)
            pe_attrs.append(g.point_edge_attr)
            fac_xs.append(g.facet_x)
            pf_i = g.pf_edge_index
            if pf_i.numel() > 0:
                pf_offset = pf_i.new_tensor([[pt_off], [fac_off]])
                pf_idxs.append(pf_i + pf_offset)
            else:
                pf_idxs.append(pf_i)
            pf_attrs.append(g.pf_edge_attr)
            tri_pts.append(g.triangle_points + pt_off)
            tri_faces.append(g.triangle_face + face_off)
            te_idxs.append(g.triangle_edge_index + tri_off)
            te_attrs.append(g.triangle_edge_attr)
            face_xs.append(g.face_x)
            if has_v1:
                v1_pts.append(g.v1_point_x_inv)
                v1_faces.append(g.v1_face_x_inv)

            num_points_list.append(m)
            num_faces_list.append(n_face)
            num_facets_list.append(n_fac)
            pt_off += m
            fac_off += n_fac
            face_off += n_face
            tri_off += n_tri

    return CollatedV2Batch(
        num_graphs=len(graphs),
        num_points=pt_off,
        num_points_per_graph=torch.tensor(num_points_list, dtype=torch.long),
        num_facets=torch.tensor(num_facets_list, dtype=torch.long),
        num_faces=torch.tensor(num_faces_list, dtype=torch.long),
        num_triangles=tri_off,
        point_x=torch.cat(pt_xs, dim=0),
        point_edge_index=torch.cat(pe_idxs, dim=1),
        point_edge_attr=torch.cat(pe_attrs, dim=0),
        facet_x=torch.cat(fac_xs, dim=0),
        pf_edge_index=torch.cat(pf_idxs, dim=1),
        pf_edge_attr=torch.cat(pf_attrs, dim=0),
        triangle_points=torch.cat(tri_pts, dim=0),
        triangle_face=torch.cat(tri_faces, dim=0),
        triangle_edge_index=torch.cat(te_idxs, dim=1),
        triangle_edge_attr=torch.cat(te_attrs, dim=0),
        face_x=torch.cat(face_xs, dim=0),
        v1_point_x_inv=torch.cat(v1_pts, dim=0) if has_v1 else None,
        v1_face_x_inv=torch.cat(v1_faces, dim=0) if has_v1 else None,
    )

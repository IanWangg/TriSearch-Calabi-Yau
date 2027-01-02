"""Use upstream cyopt.GA with shared FRST starts and logical query accounting.

Only initialization and the fitness callback are adapted. Selection, crossover,
mutation, elitism and within-generation DNA uniqueness remain upstream code.
Imports are lazy so other algorithms do not require the optional dependency.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import hashlib
from importlib.metadata import distribution
from itertools import combinations
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import unquote, urlparse

from mdp.cy_state_record import CyStateRecord, canonical_simplices


def cyopt_metadata():
    package = distribution("cyopt")
    digest = hashlib.sha256()
    for entry in sorted(package.files or [], key=str):
        if str(entry).startswith("cyopt/") and str(entry).endswith(".py"):
            digest.update(str(entry).encode())
            digest.update(package.locate_file(entry).read_bytes())
    origin = json.loads(package.read_text("direct_url.json") or "{}")
    metadata = dict(version=package.version, installed_source_sha256=digest.hexdigest(), origin=origin)
    url = urlparse(origin.get("url", ""))
    if url.scheme == "file":
        source = Path(unquote(url.path))
        if source.is_dir():
            for key, args in (("source_commit", ["rev-parse", "HEAD"]),
                              ("source_status", ["status", "--porcelain"])):
                result = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True)
                metadata[key] = result.stdout.strip() if result.returncode == 0 else None
    return metadata


def _label_face_triangulations(face, triangulations):
    """Restore ambient labels after grow_frt creates a local 2D polytope."""
    points = dict(zip((tuple(point) for point in face.points()), face.labels))
    optimal_points = dict(zip((tuple(point) for point in face.points(optimal=True)), face.labels))
    result = []
    for triang in triangulations:
        coordinates = [tuple(point) for point in triang.points()]
        lookup = points if set(coordinates) == set(points) else optimal_points
        if set(coordinates) != set(lookup):
            raise ValueError("A sampled triangulation does not contain the requested face points.")
        labels = {int(label): int(lookup[point]) for label, point in zip(triang.labels, coordinates)}
        if any(label != ambient for label, ambient in labels.items()):
            triang = face.as_poly().triangulate(
                simplices=[[labels[int(label)] for label in simplex] for simplex in triang.simplices()],
                include_points_interior_to_facets=True, make_star=False, check_input_simplices=False,
            )
        result.append(triang)
    return result


class _LazyFaceTriangList:
    """Lazy per-entry 2-face Triangulation sequence compatible with cyopt.frst."""

    __slots__ = ("_poly_face", "_entries", "_face_poly", "_cache")

    def __init__(self, poly_face, entries):
        self._poly_face = poly_face
        self._entries = tuple(
            tuple(tuple(int(v) for v in simplex) for simplex in entry)
            for entry in entries
        )
        self._face_poly = None
        self._cache: dict[int, object] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self._entries)))]
        n = len(self._entries)
        i = int(idx)
        if i < 0:
            i += n
        if not (0 <= i < n):
            raise IndexError(idx)
        tri = self._cache.get(i)
        if tri is None:
            if self._face_poly is None:
                self._face_poly = self._poly_face.as_poly()
            tri = self._face_poly.triangulate(
                simplices=[list(simplex) for simplex in self._entries[i]],
                include_points_interior_to_facets=True,
                make_star=False,
                check_input_simplices=False,
            )
            self._cache[i] = tri
        return tri

    def __iter__(self):
        for i in range(len(self._entries)):
            yield self[i]


def _prepare_2d_face_poly(poly, face_idx: int):
    from cytools import Polytope
    from cytools.ntfe import face_triangulations as ft_mod

    poly_face = poly.faces(2)[face_idx]
    fp = poly_face.as_poly()
    poly2d = Polytope(fp.points(optimal=True)) if fp.ambient_dim() != 2 else fp
    pts = poly2d.points()
    pts_xy = [(int(pt[0]), int(pt[1])) for pt in pts]
    pts_i = poly2d.points(as_indices=True)
    raw_bdry = ft_mod.basic_geometry.get_bdry(poly2d)
    bdry = frozenset(frozenset(int(v) for v in e) for e in raw_bdry)
    return poly_face, poly2d, pts_xy, pts_i, bdry, raw_bdry


def _grow_ft_simps_pure(
    pts_xy: list[tuple[int, int]],
    pts_i,
    bdry: frozenset[frozenset[int]],
    seed: int,
) -> tuple[tuple[int, int, int], ...] | None:
    """Exact pure-integer replica of CYTools `Polytope.grow_ft` without per-call NumPy/Triangulation overhead."""
    import numpy as np

    rand_gen = np.random.Generator(np.random.PCG64(seed=seed))
    choice = rand_gen.choice
    shuffle = rand_gen.shuffle

    while True:
        s_arr = choice(pts_i, 3, replace=False)
        i0, i1, i2 = int(s_arr[0]), int(s_arr[1]), int(s_arr[2])
        x0, y0 = pts_xy[i0]
        x1, y1 = pts_xy[i1]
        x2, y2 = pts_xy[i2]
        if abs(x0 * (y1 - y2) + x1 * (y2 - y0) + x2 * (y0 - y1)) == 1:
            start = sorted((i0, i1, i2))
            break

    s0, s1, s2 = start[0], start[1], start[2]
    simps = {(s0, s1, s2)}
    e01 = frozenset((s0, s1))
    e02 = frozenset((s0, s2))
    e12 = frozenset((s1, s2))
    edges = {e01, e02, e12}
    choosable = edges - bdry
    edges_bounds: dict[frozenset[int], tuple[tuple[int, int], tuple[int, int]]] = {}
    for u, v, ef in ((s0, s1, e01), (s0, s2, e02), (s1, s2, e12)):
        ux, uy = pts_xy[u]
        vx, vy = pts_xy[v]
        edges_bounds[ef] = (
            (ux if ux < vx else vx, uy if uy < vy else vy),
            (ux if ux > vx else vx, uy if uy > vy else vy),
        )

    pts_i_list = [int(x) for x in pts_i]
    while choosable:
        edge_arr = choice(list(choosable))
        e_a_raw, e_b_raw = tuple(edge_arr)
        e_a, e_b = int(e_a_raw), int(e_b_raw)
        edge = frozenset((e_a, e_b))
        ax, ay = pts_xy[e_a]
        bx, by = pts_xy[e_b]
        to_try = [idx for idx in pts_i_list if idx != e_a and idx != e_b]
        shuffle(to_try)

        while True:
            if not to_try:
                return None
            i = to_try.pop()
            if e_a < e_b:
                cand = (i, e_a, e_b) if i < e_a else ((e_a, i, e_b) if i < e_b else (e_a, e_b, i))
            else:
                cand = (i, e_b, e_a) if i < e_b else ((e_b, i, e_a) if i < e_a else (e_b, e_a, i))
            if cand in simps:
                continue

            ix, iy = pts_xy[i]
            if abs(ax * (by - iy) + bx * (iy - ay) + ix * (ay - by)) != 1:
                continue

            en0 = frozenset((e_a, i))
            en1 = frozenset((e_b, i))
            b0 = edges_bounds.get(en0)
            if b0 is None:
                b0 = (
                    (ax if ax < ix else ix, ay if ay < iy else iy),
                    (ax if ax > ix else ix, ay if ay > iy else iy),
                )
                edges_bounds[en0] = b0
            b1 = edges_bounds.get(en1)
            if b1 is None:
                b1 = (
                    (bx if bx < ix else ix, by if by < iy else iy),
                    (bx if bx > ix else ix, by if by > iy else iy),
                )
                edges_bounds[en1] = b1
            (p0_minx, p0_miny), (p0_maxx, p0_maxy) = b0
            (p1_minx, p1_miny), (p1_maxx, p1_maxy) = b1

            any_intersect = False
            for other in edges:
                (po_minx, po_miny), (po_maxx, po_maxy) = edges_bounds[other]
                c_u, c_v = tuple(other)
                cx, cy_ = pts_xy[c_u]
                dx, dy = pts_xy[c_v]
                if not (po_maxx < p0_minx or po_maxy < p0_miny or p0_maxx < po_minx or p0_maxy < po_miny):
                    if not (
                        (ax == cx and ay == cy_)
                        or (ax == dx and ay == dy)
                        or (ix == cx and iy == cy_)
                        or (ix == dx and iy == dy)
                    ):
                        ccw1 = (cx - ax) * (dy - ay) > (cy_ - ay) * (dx - ax)
                        ccw2 = (cx - ix) * (dy - iy) > (cy_ - iy) * (dx - ix)
                        if ccw1 != ccw2:
                            ccw3 = (ix - ax) * (cy_ - ay) > (iy - ay) * (cx - ax)
                            ccw4 = (ix - ax) * (dy - ay) > (iy - ay) * (dx - ax)
                            if ccw3 != ccw4:
                                any_intersect = True
                                break
                if not (po_maxx < p1_minx or po_maxy < p1_miny or p1_maxx < po_minx or p1_maxy < po_miny):
                    if not (
                        (bx == cx and by == cy_)
                        or (bx == dx and by == dy)
                        or (ix == cx and iy == cy_)
                        or (ix == dx and iy == dy)
                    ):
                        ccw1 = (cx - bx) * (dy - by) > (cy_ - by) * (dx - bx)
                        ccw2 = (cx - ix) * (dy - iy) > (cy_ - iy) * (dx - ix)
                        if ccw1 != ccw2:
                            ccw3 = (ix - bx) * (cy_ - by) > (iy - by) * (cx - bx)
                            ccw4 = (ix - bx) * (dy - by) > (iy - by) * (dx - bx)
                            if ccw3 != ccw4:
                                any_intersect = True
                                break

            if not any_intersect:
                simps.add(cand)
                choosable.remove(edge)
                edges = edges.union((en0, en1))
                choosable ^= {en0, en1} - bdry
                break

    return tuple(sorted(simps))


def _sample_small_faces_chunk(payload: tuple) -> tuple[int, list[tuple[int, list[tuple[tuple[int, ...], ...]]]]]:
    """Worker helper: enumerate all triangulations for <= max_points 2-faces."""
    import cyopt.frst  # noqa: F401
    from mdp.cy_geometry_worker import _get_polytope

    configuration, face_indices, seed, max_points, samples = payload
    poly = _get_polytope(configuration)
    poly_faces = poly.faces(2)
    raw_lists = poly.face_triangs(
        which=list(face_indices),
        max_npts=max_points,
        N_face_triangs=samples,
        seed=seed,
    )
    out = []
    for fi, raw_tris in zip(face_indices, raw_lists):
        labeled = _label_face_triangulations(poly_faces[fi], raw_tris)
        canon_list = sorted({canonical_simplices(tri.simplices()) for tri in labeled})
        out.append((int(fi), canon_list))
    return int(configuration.index), out


def _probe_large_face(payload: tuple):
    """Phase 1 worker for a > max_points 2-face: run initial probe_attempts with memoized regularity."""
    import numpy as np
    import cyopt.frst  # noqa: F401
    from mdp.cy_geometry_worker import _get_polytope

    configuration, fi, seed, samples, probe_attempts = payload
    p_idx = int(configuration.index)
    if samples <= 0:
        return ("done", p_idx, int(fi), [])
    poly = _get_polytope(configuration)
    poly_face, poly2d, pts_xy, pts_i, bdry, raw_bdry = _prepare_2d_face_poly(poly, int(fi))

    max_tries = 100 * int(samples)
    target_probe = min(max_tries, int(probe_attempts))
    reg_cache: dict[tuple, object | None] = {}
    frt_map: dict[tuple, object] = {}
    cur_seed = int(seed)
    done_attempts = 0

    while done_attempts < target_probe and len(frt_map) < samples:
        sk = _grow_ft_simps_pure(pts_xy, pts_i, bdry, cur_seed)
        if sk is None:
            tr_fb = poly2d.grow_ft(bdry=raw_bdry, seed=cur_seed)
            cur_seed += 1
            if tr_fb.is_regular(backend=None):
                sk_fb = tuple(sorted(tuple(int(v) for v in row) for row in tr_fb.simplices()))
                reg_cache[sk_fb] = tr_fb
                frt_map[sk_fb] = tr_fb
                done_attempts += 1
            continue
        cur_seed += 1
        if sk not in reg_cache:
            tr = poly2d.triangulate(simplices=np.asarray(sk), check_input_simplices=False)
            reg_cache[sk] = tr if tr.is_regular(backend=None) else None
        t_reg = reg_cache[sk]
        if t_reg is not None:
            frt_map[sk] = t_reg
            done_attempts += 1

    if len(frt_map) == samples or done_attempts >= max_tries:
        labeled = _label_face_triangulations(poly_face, list(frt_map.values()))
        canon_list = sorted({canonical_simplices(tri.simplices()) for tri in labeled})
        return ("done", p_idx, int(fi), canon_list)

    return ("continue", p_idx, int(fi), cur_seed, done_attempts, frozenset(frt_map.keys()))


def _eval_large_face_seed_chunk(payload: tuple):
    """Phase 2 worker: evaluate a contiguous seed slice [s_start, s_start + s_count) for a saturated 2-face."""
    import numpy as np
    import cyopt.frst  # noqa: F401
    from mdp.cy_geometry_worker import _get_polytope

    configuration, fi, s_start, s_count, known_frts = payload
    poly = _get_polytope(configuration)
    _, poly2d, pts_xy, pts_i, bdry, raw_bdry = _prepare_2d_face_poly(poly, int(fi))

    local_reg: dict[tuple, bool] = {sk: True for sk in known_frts}
    seen_new_in_chunk: set[tuple] = set()
    reg_count = 0
    events: list[tuple[int, int, tuple]] = []

    for offset in range(int(s_count)):
        s = int(s_start) + offset
        sk = _grow_ft_simps_pure(pts_xy, pts_i, bdry, s)
        if sk is None:
            tr_fb = poly2d.grow_ft(bdry=raw_bdry, seed=s)
            is_r = bool(tr_fb.is_regular(backend=None))
            if is_r:
                reg_count += 1
                sk_fb = tuple(sorted(tuple(int(v) for v in row) for row in tr_fb.simplices()))
                if sk_fb not in known_frts and sk_fb not in seen_new_in_chunk:
                    seen_new_in_chunk.add(sk_fb)
                    events.append((reg_count, s + 1, sk_fb))
            continue
        is_r = local_reg.get(sk)
        if is_r is None:
            tr = poly2d.triangulate(simplices=np.asarray(sk), check_input_simplices=False)
            is_r = bool(tr.is_regular(backend=None))
            local_reg[sk] = is_r
        if is_r:
            reg_count += 1
            if sk not in known_frts and sk not in seen_new_in_chunk:
                seen_new_in_chunk.add(sk)
                events.append((reg_count, s + 1, sk))

    return reg_count, int(s_start) + int(s_count), events


def _finalize_large_face(payload: tuple) -> tuple[int, int, list[tuple[tuple[int, ...], ...]]]:
    """Reconstruct ambient-labeled canonical 2-face triangulations from 2D local simplex tuples."""
    import numpy as np
    import cyopt.frst  # noqa: F401
    from mdp.cy_geometry_worker import _get_polytope

    configuration, fi, frt_simps_keys = payload
    poly = _get_polytope(configuration)
    poly_face, poly2d, *_ = _prepare_2d_face_poly(poly, int(fi))
    tris = [
        poly2d.triangulate(simplices=np.asarray(sk), check_input_simplices=False)
        for sk in frt_simps_keys
    ]
    labeled = _label_face_triangulations(poly_face, tris)
    canon_list = sorted({canonical_simplices(tri.simplices()) for tri in labeled})
    return int(configuration.index), int(fi), canon_list


def precompute_codebooks_parallel(
    poly_inputs: list[tuple[list, int]],
    *,
    executor,
    max_points: int = 12,
    samples: int = 1000,
    small_face_chunk: int = 8,
    probe_attempts: int = 2500,
    seed_shards_per_face: int = 20,
) -> dict[int, dict]:
    """Build bit-for-bit identical CyoptEncoding metadata across a worker pool over (polytope, 2-face) tasks."""
    import cyopt.frst  # noqa: F401
    from concurrent.futures import as_completed
    from mdp.cy_geometry_worker import _get_polytope, _triangulate

    if not poly_inputs:
        return {}

    per_poly_ctx: dict[int, dict] = {}
    large_probes: list[tuple[tuple[int, int, int], tuple]] = []
    small_tasks: list[tuple[tuple[int, int, int], tuple]] = []

    for starts, seed in poly_inputs:
        if not starts:
            raise ValueError("CyoptEncoding requires at least one start state.")
        configuration = starts[0].configuration
        if any(state.configuration != configuration for state in starts):
            raise ValueError("A cyopt codebook must contain exactly one point configuration.")
        p_idx = int(configuration.index)
        t_poly0 = time.perf_counter()
        poly = _get_polytope(configuration)
        if not poly.is_reflexive():
            raise ValueError("FRST optimization requires reflexive polytopes.")
        poly_faces = poly.faces(2)
        face_point_counts = [len(face.points()) for face in poly_faces]
        init_triangs = [
            _triangulate(poly, state.configuration, canonical_simplices(state.simplices))
            for state in starts
        ]
        init_restr_by_start = [
            [canonical_simplices(restr.simplices()) for restr in triang.restrict(as_poly=True)]
            for triang in init_triangs
        ]
        per_poly_ctx[p_idx] = {
            "configuration": configuration,
            "starts": list(starts),
            "seed": int(seed),
            "n_faces": len(poly_faces),
            "face_point_counts": face_point_counts,
            "init_restr_by_start": init_restr_by_start,
            "face_sets": [set() for _ in range(len(poly_faces))],
            "t0": t_poly0,
        }

        small_indices: list[int] = []
        for fi, npts in enumerate(face_point_counts):
            if npts > max_points:
                large_probes.append((
                    (-npts, p_idx, fi),
                    (configuration, fi, int(seed), int(samples), int(probe_attempts)),
                ))
            else:
                small_indices.append(fi)
        step = max(1, int(small_face_chunk))
        for chunk_start in range(0, len(small_indices), step):
            chunk = tuple(small_indices[chunk_start:chunk_start + step])
            max_cnt = max(face_point_counts[fi] for fi in chunk)
            small_tasks.append((
                (-max_cnt, p_idx, chunk[0]),
                (configuration, chunk, int(seed), int(max_points), int(samples)),
            ))

    large_probes.sort(key=lambda item: item[0])
    small_tasks.sort(key=lambda item: item[0])

    probe_futs = [executor.submit(_probe_large_face, payload) for _, payload in large_probes]
    small_futs = [executor.submit(_sample_small_faces_chunk, payload) for _, payload in small_tasks]

    active_saturated: dict[tuple[int, int], dict] = {}
    for fut in as_completed(probe_futs):
        res = fut.result()
        if res[0] == "done":
            _, p_idx, fi, canon_list = res
            per_poly_ctx[p_idx]["face_sets"][fi].update(canon_list)
        else:
            _, p_idx, fi, next_seed, done_attempts, found_fset = res
            active_saturated[(p_idx, fi)] = {
                "configuration": per_poly_ctx[p_idx]["configuration"],
                "next_seed": int(next_seed),
                "done_attempts": int(done_attempts),
                "max_tries": 100 * int(samples),
                "found_frts": set(found_fset),
            }

    for fut in as_completed(small_futs):
        p_idx, face_results = fut.result()
        face_sets = per_poly_ctx[p_idx]["face_sets"]
        for fi, canon_list in face_results:
            face_sets[fi].update(canon_list)

    # Phase 2: Shard remaining 100*N seed streams in parallel across the worker pool for saturated faces.
    finalize_payloads: list[tuple] = []
    n_shards = max(1, int(seed_shards_per_face))
    while active_saturated:
        chunk_futs_by_key: dict[tuple[int, int], list] = {}
        for key, st in active_saturated.items():
            p_idx, fi = key
            rem = st["max_tries"] - st["done_attempts"]
            seed_span = int(rem * 1.05) + 128
            chunk_sz = max(256, (seed_span + n_shards - 1) // n_shards)
            known_snap = frozenset(st["found_frts"])
            futs_for_face = []
            for offset in range(0, seed_span, chunk_sz):
                cnt = min(chunk_sz, seed_span - offset)
                futs_for_face.append(
                    executor.submit(
                        _eval_large_face_seed_chunk,
                        (st["configuration"], fi, st["next_seed"] + offset, cnt, known_snap),
                    )
                )
            chunk_futs_by_key[key] = futs_for_face

        completed_keys: list[tuple[int, int]] = []
        for key, futs_for_face in chunk_futs_by_key.items():
            p_idx, fi = key
            st = active_saturated[key]
            finished = False
            for fut in futs_for_face:
                reg_count, chunk_end_seed, events = fut.result()
                if finished:
                    continue
                rem_before = st["max_tries"] - st["done_attempts"]
                for r_rank, seed_after, sk in events:
                    if r_rank > rem_before:
                        break
                    st["found_frts"].add(sk)
                    if len(st["found_frts"]) == samples:
                        st["done_attempts"] += r_rank
                        st["next_seed"] = seed_after
                        finished = True
                        break
                if finished:
                    continue
                if reg_count >= rem_before:
                    st["done_attempts"] = st["max_tries"]
                    finished = True
                    continue
                st["done_attempts"] += reg_count
                st["next_seed"] = chunk_end_seed

            if finished or st["done_attempts"] >= st["max_tries"]:
                completed_keys.append(key)
                finalize_payloads.append((st["configuration"], fi, tuple(st["found_frts"])))

        for key in completed_keys:
            active_saturated.pop(key, None)

    if finalize_payloads:
        fin_futs = [executor.submit(_finalize_large_face, p) for p in finalize_payloads]
        for fut in as_completed(fin_futs):
            p_idx, fi, canon_list = fut.result()
            per_poly_ctx[p_idx]["face_sets"][fi].update(canon_list)

    out_meta: dict[int, dict] = {}
    for p_idx, info in per_poly_ctx.items():
        face_sets = info["face_sets"]
        for start_restrs in info["init_restr_by_start"]:
            for fi, r_canon in enumerate(start_restrs):
                face_sets[fi].add(r_canon)
        codebook = [sorted(s) for s in face_sets]
        interesting = [fi for fi, entries in enumerate(codebook) if len(entries) > 1]
        bounds = tuple((0, len(codebook[fi]) - 1) for fi in interesting)

        initial_dna: dict[str, tuple[int, ...]] = {}
        for state, start_restrs in zip(info["starts"], info["init_restr_by_start"]):
            dna_parts: list[int] = []
            for fi in interesting:
                target = start_restrs[fi]
                entries = codebook[fi]
                pos = bisect_left(entries, target)
                if pos >= len(entries) or entries[pos] != target:
                    raise ValueError(f"Face {fi} restriction does not match any known triangulation.")
                dna_parts.append(int(pos))
            initial_dna[state.key] = tuple(dna_parts)

        out_meta[p_idx] = dict(
            format_version=1,
            polytope_index=p_idx,
            seed=info["seed"],
            max_points=int(max_points),
            samples=int(samples),
            bounds=bounds,
            face_label_mapping="ambient_labels_by_coordinates",
            face_point_counts=info["face_point_counts"],
            face_triangulations=codebook,
            codebook_sha256=hashlib.sha256(json.dumps(codebook, separators=(",", ":")).encode()).hexdigest(),
            starts=[dict(state_key=state.key, dna=initial_dna[state.key]) for state in info["starts"]],
            preparation_wall_sec=time.perf_counter() - info["t0"],
        )
    return out_meta


class CyoptEncoding:
    """One sorted, audited 2-face codebook shared by this polytope's starts."""

    def __init__(self, starts, *, seed: int, max_points: int, samples: int):
        import cyopt.frst  # noqa: F401; installs the upstream encoding methods
        from mdp.cy_geometry_worker import _get_polytope, _triangulate

        started = time.perf_counter()
        self.configuration = starts[0].configuration
        if any(state.configuration != self.configuration for state in starts):
            raise ValueError("A cyopt codebook must contain exactly one point configuration.")
        self.polytope = _get_polytope(self.configuration)
        # _get_polytope may retain a prepped object from an earlier evaluation.
        # Rebuild the codebook for this run's declared sampling parameters.
        self.polytope._cyopt_prepped = False
        faces = self.polytope.face_triangs(max_npts=max_points, N_face_triangs=samples, seed=seed)
        faces = [_label_face_triangulations(face, triangulations)
                 for face, triangulations in zip(self.polytope.faces(2), faces)]
        face_maps = [{canonical_simplices(tri.simplices()): tri for tri in face} for face in faces]
        initial_triangs = [_triangulate(self.polytope, state.configuration, canonical_simplices(state.simplices))
                          for state in starts]
        # Sampling large faces must never make a supplied start unrepresentable.
        # Include restrictions from inputs only, before querying any objectives.
        for triang in initial_triangs:
            for index, restriction in enumerate(triang.restrict(as_poly=True)):
                face_maps[index].setdefault(canonical_simplices(restriction.simplices()), restriction)
        faces = [[mapping[key] for key in sorted(mapping)] for mapping in face_maps]
        self.polytope.prep_for_optimizers(face_triangs=faces)
        self._face_triangs = list(self.polytope._cyopt_face_triangs)
        self._interesting = list(self.polytope._cyopt_interesting)
        self._face_simp_sets = list(self.polytope._cyopt_face_simp_sets)
        self.bounds = self.polytope._cyopt_bounds
        self.initial_dna = {state.key: self.polytope.triang_to_dna(triang)
                            for state, triang in zip(starts, initial_triangs)}
        codebook = [sorted(mapping) for mapping in face_maps]
        self.metadata = dict(
            format_version=1, polytope_index=self.configuration.index, seed=seed,
            max_points=max_points, samples=samples, bounds=self.bounds,
            face_label_mapping="ambient_labels_by_coordinates",
            face_point_counts=[len(face.points()) for face in self.polytope.faces(2)],
            face_triangulations=codebook,
            codebook_sha256=hashlib.sha256(json.dumps(codebook, separators=(",", ":")).encode()).hexdigest(),
            starts=[dict(state_key=state.key, dna=self.initial_dna[state.key]) for state in starts],
            preparation_wall_sec=time.perf_counter() - started,
        )
        self._prepare_roundtrip_index()

    @classmethod
    def from_precomputed(cls, configuration, metadata: dict, starts=()) -> "CyoptEncoding":
        """Reconstruct an exact CyoptEncoding lazily from a precomputed codebook without re-sampling 2-faces."""
        import cyopt.frst  # noqa: F401
        from mdp.cy_geometry_worker import _get_polytope

        if starts and any(state.configuration != configuration for state in starts):
            raise ValueError("A cyopt codebook must contain exactly one point configuration.")
        if int(configuration.index) != int(metadata["polytope_index"]):
            raise ValueError("Precomputed codebook polytope_index does not match configuration.")

        inst = cls.__new__(cls)
        inst.configuration = configuration
        inst.polytope = _get_polytope(configuration)
        if not inst.polytope.is_reflexive():
            raise ValueError("FRST optimization requires reflexive polytopes.")

        codebook = metadata["face_triangulations"]
        poly_faces = inst.polytope.faces(2)
        if len(poly_faces) != len(codebook):
            raise ValueError("Precomputed codebook 2-face count does not match reconstructed polytope.")

        lazy_faces = [
            _LazyFaceTriangList(poly_face, entries)
            for poly_face, entries in zip(poly_faces, codebook)
        ]
        interesting = [i for i, entries in enumerate(codebook) if len(entries) > 1]
        bounds = tuple((0, len(codebook[i]) - 1) for i in interesting)
        expected_bounds = tuple(tuple(int(x) for x in b) for b in metadata["bounds"])
        if bounds != expected_bounds:
            raise ValueError("Reconstructed cyopt bounds differ from precomputed metadata.")

        face_simp_sets = [
            [frozenset(tuple(int(v) for v in s) for s in entry) for entry in entries]
            for entries in codebook
        ]
        inst._face_triangs = lazy_faces
        inst._interesting = interesting
        inst._face_simp_sets = face_simp_sets
        inst.bounds = bounds

        # Keep Polytope monkey-patched attributes synchronized for upstream callers.
        inst.polytope._cyopt_face_triangs = lazy_faces
        inst.polytope._cyopt_interesting = interesting
        inst.polytope._cyopt_bounds = bounds
        inst.polytope._cyopt_face_simp_sets = face_simp_sets
        inst.polytope._cyopt_prepped = True

        inst.initial_dna = {
            str(entry["state_key"]): tuple(int(x) for x in entry["dna"])
            for entry in metadata.get("starts", ())
        }
        for state in starts:
            if state.key not in inst.initial_dna:
                raise ValueError(f"Missing initial DNA for start {state.key!r} in precomputed codebook.")
        inst.metadata = dict(metadata)
        inst._prepare_roundtrip_index()
        return inst

    def _prepare_roundtrip_index(self) -> None:
        poly_faces = self.polytope.faces(2)
        label_to_pos: dict[int, set[int]] = {}
        expected_sets = []
        for pos, f_idx in enumerate(self._interesting):
            for lbl in poly_faces[f_idx].labels:
                label_to_pos.setdefault(int(lbl), set()).add(pos)
            expected_sets.append(self._face_simp_sets[f_idx])
        self._rt_label_to_pos = {lbl: frozenset(pos_set) for lbl, pos_set in label_to_pos.items()}
        self._rt_expected_sets = tuple(expected_sets)

    def _verify_dna_roundtrip_fast(self, canon_simps: tuple[tuple[int, ...], ...], dna: tuple[int, ...]) -> bool:
        expected_sets = self._rt_expected_sets
        n_pos = len(expected_sets)
        if len(dna) != n_pos:
            return False
        for pos, idx in enumerate(dna):
            if not (0 <= int(idx) < len(expected_sets[pos])):
                return False
        if n_pos == 0:
            return True
        l2p = self._rt_label_to_pos
        observed: list[set[tuple[int, ...]]] = [set() for _ in range(n_pos)]
        for s in canon_simps:
            active = [v for v in s if v in l2p]
            if len(active) >= 3:
                for a, b, c in combinations(active, 3):
                    common = l2p[a] & l2p[b] & l2p[c]
                    if common:
                        tri = (a, b, c)
                        for pos in common:
                            observed[pos].add(tri)
        for pos, idx in enumerate(dna):
            if observed[pos] != expected_sets[pos][int(idx)]:
                return False
        return True

    def _dna_to_frst_isolated(self, dna_tuple: tuple[int, ...]):
        triangs: list = [None] * len(self._face_triangs)
        for i, face_idx in enumerate(self._interesting):
            face_list = self._face_triangs[face_idx]
            idx = max(0, min(dna_tuple[i], len(face_list) - 1))
            triangs[face_idx] = face_list[idx]
        for face_idx, ft in enumerate(self._face_triangs):
            if triangs[face_idx] is None:
                triangs[face_idx] = ft[0]
        return self.polytope.triangfaces_to_frst(triangs)

    def decode_simplices(self, dna) -> tuple[tuple[int, ...], ...] | None:
        """Decode ``dna`` into validated canonical 4-simplices, or ``None`` if non-solid cone."""
        from core.cytools_config import REGULARITY_BACKEND

        dna_tuple = tuple(int(x) for x in dna)
        triang = self._dna_to_frst_isolated(dna_tuple)
        if triang is None:
            return None  # Upstream's explicit non-solid-cone result, not an exception.
        if not (triang.is_fine() and triang.is_star() and triang.is_regular(backend=REGULARITY_BACKEND)):
            raise ValueError("cyopt decoded a candidate that is not an FRST.")
        canon_simps = canonical_simplices(triang.simplices())
        if not self._verify_dna_roundtrip_fast(canon_simps, dna_tuple):
            raise ValueError("cyopt DNA round trip changed the requested face triangulations.")
        return canon_simps

    def decode(self, dna, initial):
        if dna == self.initial_dna[initial.key]:
            return initial  # Preserve the exact supplied full FRST for this DNA.
        canon_simps = self.decode_simplices(dna)
        if canon_simps is None:
            return None
        # simplices() returns polytope labels, matching the shared worker protocol.
        return CyStateRecord(self.configuration, frozenset(canon_simps),
                             initial.neighbor_mode, True, True)


@dataclass
class CyoptGAAlgorithm:
    population_size: int = 50
    mutation_rate: float = 0.1
    elitism: int = 1
    max_stalled_generations: int = 20
    encoding: CyoptEncoding | None = field(default=None, repr=False)
    name: str = field(default="cyopt_ga", init=False)

    def run_population(self, context) -> str:
        from cyopt import GA, TupleSpace
        from eval.rollout import ObjectiveBudgetExhausted

        if context.remaining_budget == 0:
            return "budget_exhausted"
        if self.encoding is None:
            raise RuntimeError("cyopt_ga requires a prepared CyoptEncoding.")
        initial_dna = self.encoding.initial_dna[context.initial.state.key]
        if not self.encoding.bounds:
            return "dna_space_singleton"
        size = 1
        for lo, hi in self.encoding.bounds:
            size *= hi - lo + 1
        # Upstream can shrink populations below 4 after the first generation.
        # Keep its constructor minimum while preventing an oversized elite slice.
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
                if dna != initial_dna:
                    raise RuntimeError("cyopt did not seed its first population member from the shared start.")
                value = context.initial.objective  # Known q=0 value; no second query.
            else:
                if context.remaining_budget == 0:
                    raise ObjectiveBudgetExhausted
                candidate = context.materialize_candidate(self.encoding, dna)
                if candidate is None:
                    context.reject(dna, "non_solid_cone")
                    return float("inf")  # GA fitness only, never an objective/logged volume.
                value = context.evaluate_candidate(candidate, dna=dna)
            return -value if context.goal == "max" else value

        optimizer = GA(fitness_fn=fitness, space=SeededSpace(self.encoding.bounds),
                       population_size=self.population_size, mutation_rate=self.mutation_rate,
                       elitism=effective_elitism, seed=context.seed, cache_size=0,
                       selection="tournament", crossover="npoint", mutation_k=1)
        generation, stalled = 0, 0
        try:
            while context.remaining_budget:
                before = context.remaining_budget
                with context.generation(generation, effective_elitism=effective_elitism):
                    # run(0) performs upstream population initialization only.
                    optimizer.run(0 if generation == 0 else 1)
                stalled = stalled + 1 if context.remaining_budget == before else 0
                if stalled >= self.max_stalled_generations:
                    return "no_feasible_offspring"
                generation += 1
        except ObjectiveBudgetExhausted:
            pass
        return "budget_exhausted"

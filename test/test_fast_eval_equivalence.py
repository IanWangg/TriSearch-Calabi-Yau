"""Strict equivalence, fallback, and hardware-safety tests for accelerated CYJump evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core.fast_mori_cap import (
    clear_fast_mori_caches,
    fast_mori_cap_extremal_count,
    fast_mori_cone_cap_in_basis,
)
from core.mori_extremal_rays import mosek_cone_superset, mosek_extremal_rays
from eval.config import derive_seed
from eval.rollout import run_rollout
from mdp.cy_geometry_worker import execute_geometry_request
from mdp.cy_rollout import (
    CYRandomRolloutEngine,
    build_cy_rollout_collection,
    create_transition_pool,
    load_cy_sample_rows,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gpu7_safety_guard_rejects_damaged_gpu(monkeypatch):
    import sys

    scripts_dir = str(REPO_ROOT / "eval" / "sweep" / "multi_objective_prior_20261129" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_befs import _configure_device_environment, _resolve_safe_gpu_indices

    with pytest.raises(ValueError, match="GPU 7"):
        _resolve_safe_gpu_indices([0, 7])

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,7")
    with pytest.raises(ValueError, match="GPU 7"):
        _resolve_safe_gpu_indices([0, 1])

    # --surrogate-cpu must mask CUDA_VISIBLE_DEVICES="" even if parent env contained GPU 7,
    # while still rejecting an explicit --gpu-ids containing 7.
    with pytest.raises(ValueError, match="GPU 7"):
        _configure_device_environment([0, 7], surrogate_cpu=True)
    assert _configure_device_environment(None, surrogate_cpu=True) == []
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,4,6")
    assert _resolve_safe_gpu_indices([2, 6]) == [0, 2]
    assert _resolve_safe_gpu_indices(None) == [0, 1, 2]

    # Physical GPU 0 is not in CUDA_VISIBLE_DEVICES="2,4,6"; must raise rather than alias to logical 0.
    with pytest.raises(ValueError, match="not present"):
        _resolve_safe_gpu_indices([0, 2])

    # Duplicate physical IDs must be rejected rather than silently double-subscribing one device.
    with pytest.raises(ValueError, match="Duplicate"):
        _resolve_safe_gpu_indices([2, 2])

    # Negative entries in CUDA_VISIBLE_DEVICES must be rejected.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with pytest.raises(ValueError, match="negative"):
        _resolve_safe_gpu_indices([0])


def test_fast_mori_cone_cap_and_extremal_count_exact_across_mutations(monkeypatch):
    pytest.importorskip("cytools")
    pytest.importorskip("cyopt")
    from core.cytools_config import configure_cytools
    from eval.algorithm.cyopt_ga import CyoptEncoding

    configure_cytools(worker=True)
    clear_fast_mori_caches()

    sample_path = REPO_ROOT / "data" / "cy" / "favorable_large_v1" / "train" / "h11_35.samples.jsonl"
    if not sample_path.is_file():
        sample_path = REPO_ROOT / "data" / "cy" / "two_neighbors_h11_12.samples.jsonl"
    row = load_cy_sample_rows(str(sample_path), max_rows=1)[0]
    row_trim = {**row, "frst_list": row["frst_list"][:1]}
    p_idx = int(row["polytope_index"])

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            [row_trim],
            include_points_interior_to_facets=False,
            neighbor_mode="two_neighbors",
            transition_pool=pool,
            include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:1]
        enc = CyoptEncoding(starts, seed=derive_seed(0, "cyopt_encoding", p_idx), max_points=12, samples=200)
        dna0 = tuple(enc.initial_dna[starts[0].key])

        rng = np.random.default_rng(123)
        tested = 0
        cur_dna = dna0
        for step in range(15):
            if step > 0 and enc.bounds:
                pos = int(rng.integers(len(enc.bounds)))
                lo, hi = enc.bounds[pos]
                val = int(rng.integers(lo, hi + 1))
                cand = cur_dna[:pos] + (val,) + cur_dna[pos + 1:]
                tr = enc.polytope.dna_to_frst(cand)
                if tr is None:
                    continue
                cur_dna = cand
            else:
                tr = enc.polytope.dna_to_frst(cur_dna)
                assert tr is not None

            cy = tr.get_cy()
            orig_rays = np.asarray(cy.mori_cone_cap(in_basis=True).rays(), dtype=np.int64)
            fast_rays = np.asarray(fast_mori_cone_cap_in_basis(cy).rays(), dtype=np.int64)
            assert np.array_equal(orig_rays, fast_rays)

            expected_ext = mosek_extremal_rays(orig_rays)
            fast_count = fast_mori_cap_extremal_count(cy, backend="mosek")
            assert fast_count == float(len(expected_ext))

            sup = mosek_cone_superset(orig_rays)
            assert np.array_equal(mosek_extremal_rays(sup), expected_ext)
            tested += 1
            if tested >= 5:
                break
        assert tested >= 3

        # Verify clean fallback when disabled or unsupported
        monkeypatch.setenv("CY_DISABLE_FAST_MORI_CAP", "1")
        cy0 = enc.polytope.dna_to_frst(dna0).get_cy()
        assert fast_mori_cap_extremal_count(cy0, backend="mosek") == float(
            len(mosek_extremal_rays(cy0.mori_cone_cap(in_basis=True).rays()))
        )


def test_fast_mori_cap_fallbacks_on_mock_and_overflow_geometries():
    called = {"count": 0}
    fake_cone = SimpleNamespace(
        rays=lambda: np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64),
        extremal_rays=lambda: np.array([[1, 0], [0, 1]], dtype=np.int64),
    )

    def fake_mori_cap(*, in_basis=False):
        assert in_basis is True
        called["count"] += 1
        return fake_cone

    # Overflow coordinates (> 10,000) must fall back safely to cy.mori_cone_cap
    big_pts = np.array([[0, 0, 0, 0], [20000, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.int64)
    fake_tri = SimpleNamespace(points=lambda: big_pts)
    fake_cy = SimpleNamespace(
        _is_hypersurface=True,
        ambient_variety=lambda: SimpleNamespace(triangulation=lambda: fake_tri),
        polytope=lambda: SimpleNamespace(),
        divisor_basis=lambda: np.array([1, 2], dtype=np.int64),
        mori_cone_cap=fake_mori_cap,
    )
    assert fast_mori_cone_cap_in_basis(fake_cy) is fake_cone
    assert fast_mori_cap_extremal_count(fake_cy, backend="mosek") == 2.0
    assert called["count"] == 2


def test_precomputed_codebook_and_worker_batch_decode_switch_seeds_cleanly():
    pytest.importorskip("cytools")
    pytest.importorskip("cyopt")
    from core.cytools_config import configure_cytools
    from eval.algorithm.cyopt_ga import CyoptEncoding

    configure_cytools(worker=True)
    fixture = REPO_ROOT / "data" / "cy" / "two_neighbors_h11_12.samples.jsonl"
    row = load_cy_sample_rows(str(fixture), max_rows=1)[0]
    row_trim = {**row, "frst_list": row["frst_list"][:1]}
    p_idx = int(row["polytope_index"])

    with create_transition_pool(num_workers=2) as pool:
        col = build_cy_rollout_collection(
            [row_trim],
            include_points_interior_to_facets=False,
            neighbor_mode="two_neighbors",
            transition_pool=pool,
            include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:1]
        st0 = starts[0]
        enc_a = CyoptEncoding(starts, seed=101, max_points=10, samples=32)
        enc_b = CyoptEncoding(starts, seed=202, max_points=10, samples=16)
        rebuilt_a = CyoptEncoding.from_precomputed(st0.configuration, enc_a.metadata, starts=starts)
        assert rebuilt_a.metadata["codebook_sha256"] == enc_a.metadata["codebook_sha256"]
        assert rebuilt_a.bounds == enc_a.bounds
        assert rebuilt_a.initial_dna == enc_a.initial_dna

        rng = np.random.default_rng(9)
        dnas_a = [
            tuple(int(rng.integers(lo, hi + 1)) for lo, hi in enc_a.bounds)
            for _ in range(16)
        ]
        dnas_b = [
            tuple(int(rng.integers(lo, hi + 1)) for lo, hi in enc_b.bounds)
            for _ in range(12)
        ]

        ref_a = [enc_a.decode_simplices(d) for d in dnas_a]
        fast_a = [rebuilt_a.decode_simplices(d) for d in dnas_a]
        assert fast_a == ref_a

        # Alternate two distinct codebooks for the same configuration on the worker pool
        req_a = {
            "operation": "decode_dna_batch",
            "configuration": st0.configuration,
            "polytope_index": p_idx,
            "codebook_sha256": enc_a.metadata["codebook_sha256"],
            "bounds": enc_a.metadata["bounds"],
            "face_triangulations": enc_a.metadata["face_triangulations"],
            "dnas": dnas_a,
        }
        req_b = {
            "operation": "decode_dna_batch",
            "configuration": st0.configuration,
            "polytope_index": p_idx,
            "codebook_sha256": enc_b.metadata["codebook_sha256"],
            "bounds": enc_b.metadata["bounds"],
            "face_triangulations": enc_b.metadata["face_triangulations"],
            "dnas": dnas_b,
        }
        out_a1, out_b1, out_a2 = list(pool.imap(execute_geometry_request, [req_a, req_b, req_a]))
        assert out_a1 == ref_a
        assert out_b1 == [enc_b.decode_simplices(d) for d in dnas_b]
        assert out_a2 == ref_a

        # Out-of-bounds DNA must raise ValueError identically to upstream triang_to_dna round-trip check
        if enc_a.bounds:
            bad_dna = (enc_a.bounds[0][1] + 5,) + tuple(0 for _ in enc_a.bounds[1:])
            if enc_a.polytope.dna_to_frst(bad_dna) is not None:
                with pytest.raises(ValueError, match="round trip"):
                    rebuilt_a.decode_simplices(bad_dna)


def test_parallel_per_face_codebook_and_lazy_isolation():
    pytest.importorskip("cytools")
    pytest.importorskip("cyopt")
    from concurrent.futures import ThreadPoolExecutor
    from core.cytools_config import configure_cytools
    from eval.algorithm.cyopt_ga import CyoptEncoding, precompute_codebooks_parallel

    configure_cytools(worker=True)
    fixture = REPO_ROOT / "data" / "cy" / "favorable_large_v1" / "train" / "h11_35.samples.jsonl"
    if not fixture.is_file():
        fixture = REPO_ROOT / "data" / "cy" / "favorable_25_30_v1" / "dev" / "h11_25.samples.jsonl"
    row = load_cy_sample_rows(str(fixture), max_rows=1)[0]
    row_trim = {**row, "frst_list": row["frst_list"][:2]}
    p_idx = int(row["polytope_index"])

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            [row_trim],
            include_points_interior_to_facets=False,
            neighbor_mode="two_neighbors",
            transition_pool=pool,
            include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:2]
        # Use standard max_points=12 with small sample count so different seeds yield distinct codebooks.
        serial_enc = CyoptEncoding(starts, seed=11, max_points=12, samples=8)
        other_enc = CyoptEncoding(starts, seed=29, max_points=12, samples=8)
        other_dna_probe = tuple(hi for _, hi in other_enc.bounds)
        expected_other_probe = other_enc.decode_simplices(other_dna_probe)

        with ThreadPoolExecutor(max_workers=4) as ex:
            par_map = precompute_codebooks_parallel(
                [(starts, 11)],
                executor=ex,
                max_points=12,
                samples=8,
                small_face_chunk=3,
                probe_attempts=2,
                seed_shards_per_face=4,
            )
        par_meta = par_map[p_idx]
        assert par_meta["codebook_sha256"] == serial_enc.metadata["codebook_sha256"]
        assert par_meta["bounds"] == serial_enc.metadata["bounds"]
        assert par_meta["starts"] == serial_enc.metadata["starts"]
        assert par_meta["face_triangulations"] == serial_enc.metadata["face_triangulations"]

        lazy_enc = CyoptEncoding.from_precomputed(starts[0].configuration, par_meta, starts=starts)
        # Before decoding any DNA, zero 2-face Triangulation objects have been materialized.
        assert all(len(ft._cache) == 0 for ft in lazy_enc._face_triangs)

        dna0 = serial_enc.initial_dna[starts[0].key]
        assert lazy_enc.decode_simplices(dna0) == serial_enc.decode_simplices(dna0)
        # Only 1 entry per 2-face is materialized on demand.
        assert all(len(ft._cache) <= 1 for ft in lazy_enc._face_triangs)

        # Verify zero cross-instance interference despite sharing _get_polytope(configuration).
        assert other_enc.polytope is lazy_enc.polytope
        assert other_enc.decode_simplices(other_dna_probe) == expected_other_probe


@pytest.mark.parametrize("objective_name", ["max_kcup", "min_mori_cap", "max_lightest_axion_wgc"])
def test_parallel_rollout_matches_serial_reference_across_all_three_tasks(monkeypatch, objective_name):
    pytest.importorskip("cytools")
    pytest.importorskip("cyopt")
    import sys

    scripts_dir = str(REPO_ROOT / "eval" / "sweep" / "multi_objective_prior_20261129" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from core.cytools_config import configure_cytools
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import SurrogateFaceBeFS
    from obj_common import make_reward_and_objective

    configure_cytools(worker=True)
    # Use a tracked favorable 4D polytope so all 3 tasks (including WGC) are well-defined.
    fixture = REPO_ROOT / "data" / "cy" / "favorable_25_30_v1" / "dev" / "h11_25.samples.jsonl"
    row = load_cy_sample_rows(str(fixture), max_rows=1)[0]
    row_trim = {**row, "frst_list": row["frst_list"][:1]}
    p_idx = int(row["polytope_index"])
    budget = 20  # 16 + 4 partial final batch!

    def _execute(num_workers: int, disable_fast: bool):
        clear_fast_mori_caches()
        monkeypatch.setenv("CY_DISABLE_FAST_MORI_CAP", "1" if disable_fast else "0")
        monkeypatch.setenv("CY_MORI_DIRECT_LP", "1" if disable_fast else "0")
        reward, objective_fn, spec = make_reward_and_objective(objective_name)
        with create_transition_pool(num_workers=num_workers) as pool:
            col = build_cy_rollout_collection(
                [row_trim],
                include_points_interior_to_facets=False,
                neighbor_mode="two_neighbors",
                transition_pool=pool,
                include_two_face_metadata=True,
            )
            starts = [st for st in col.initial_states if st.point_config_index == p_idx][:1]
            st0 = starts[0]
            engine = CYRandomRolloutEngine(
                collection=col,
                include_points_interior_to_facets=False,
                neighbor_mode="two_neighbors",
                reward_function=reward,
                state_cache_mode="lru",
                max_hot_states=2000,
                transition_pool=pool,
            )
            base_enc = CyoptEncoding(starts, seed=derive_seed(0, "cyopt_encoding", p_idx), max_points=12, samples=120)
            enc = (
                base_enc
                if disable_fast
                else CyoptEncoding.from_precomputed(st0.configuration, base_enc.metadata, starts=starts)
            )
            algo = SurrogateFaceBeFS(
                name="face_quota_test",
                mutations_per_parent=16,
                pool_size=48,
                mode="random_pool",
                selection_rule="face_stratified",
                face_cap=1,
                encoding=enc,
            )
            queries = []
            res = run_rollout(
                st0,
                algo,
                engine,
                objective_function=objective_fn,
                objective_goal=spec["goal"],
                objective_budget=budget,
                seed=777,
                start_index=0,
                objective_name=objective_name,
                on_query=queries.append,
            )
            return res, queries

    res_ref, q_ref = _execute(num_workers=1, disable_fast=True)
    res_ser_fast, q_ser_fast = _execute(num_workers=1, disable_fast=False)
    res_par_fast, q_par_fast = _execute(num_workers=3, disable_fast=False)

    # 1. Parallel multi-worker vs serial single-worker must be BIT-FOR-BIT identical!
    assert res_par_fast == res_ser_fast
    assert q_par_fast == q_ser_fast

    # 2. Fast parallel vs unaccelerated CYTools reference must match trajectory & values!
    assert res_par_fast.objective_queries == res_ref.objective_queries == budget
    assert res_par_fast.budget_overshoot == res_ref.budget_overshoot == 0
    assert res_par_fast.expansion_count == res_ref.expansion_count
    assert res_par_fast.termination_reason == res_ref.termination_reason
    assert [q.get("dna") for q in q_par_fast] == [q.get("dna") for q in q_ref]
    assert [q["query_index"] for q in q_par_fast] == [q["query_index"] for q in q_ref]
    if objective_name == "min_mori_cap":
        assert res_par_fast.best_objective == res_ref.best_objective
        assert [q["objective"] for q in q_par_fast] == [q["objective"] for q in q_ref]
    else:
        assert res_par_fast.best_objective == pytest.approx(res_ref.best_objective, rel=1e-12, abs=1e-12)
        for a, b in zip(q_par_fast, q_ref):
            assert a["objective"] == pytest.approx(b["objective"], rel=1e-12, abs=1e-12)


def test_prefetch_objectives_preserves_exact_failure_query_index():
    """Failed worker prefetch items must not be cached or reorder serial failure events."""
    from mdp.cy_state_record import CYPointConfiguration, CyStateRecord

    pts = ((0, 0), (1, 0), (0, 1))
    cfg = CYPointConfiguration(901, pts, pts, (0, 1, 2), True)
    states = [CyStateRecord(cfg, frozenset({(0, 1, i + 2)})) for i in range(4)]

    class FakePool:
        num_workers = 3

        def imap(self, fn, requests, chunksize=1):
            for req in requests:
                payload = req["state"]
                bad = (2 in next(iter(payload[1])))  # state index 0 has (0,1,2), index 2 has (0,1,4)
                is_fail = (4 in next(iter(payload[1])))
                if req["operation"] == "objective_safe":
                    yield (False, None) if is_fail else (True, 10.0)
                else:
                    if is_fail:
                        raise ValueError("synthetic solver failure on state 2")
                    yield 10.0

    pool = FakePool()
    engine = CYRandomRolloutEngine(
        base_states={states[0].key: states[0]},
        initial_states=[states[0]],
        transition_pool=pool,
        cache_budget_bytes=1024 * 1024,
    )
    try:
        engine.prefetch_objectives(states[1:], "max_kcup")
        assert engine.objective_value(states[1], "max_kcup") == 10.0
        with pytest.raises(ValueError, match="synthetic solver failure"):
            engine.objective_value(states[2], "max_kcup")
    finally:
        engine.close()


def test_surrogate_module_lazy_torch_import_and_remote_scorer_proxy(monkeypatch):
    """Rollout workers importing SurrogateFaceBeFS must not load Torch, and _RemoteGpuScorer must match local scoring."""
    import subprocess
    import sys
    import threading

    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import os, sys; "
                "from core.cytools_config import configure_cytools; "
                "from eval.algorithm.surrogate_face_befs import SurrogateFaceBeFS, CyoptGACachedAlgorithm; "
                "assert 'torch' not in sys.modules, 'torch imported eagerly!'; "
                "assert os.environ.get('CYTOOLS_NO_UPDATE_CHECK') == '1'; "
                "print('LAZY_OK')"
            ),
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        text=True,
    )
    assert "LAZY_OK" in out

    scripts_dir = str(REPO_ROOT / "eval" / "sweep" / "multi_objective_prior_20261129" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_befs
    from mdp.cy_state_record import CYPointConfiguration

    pts = ((0, 0), (1, 0), (0, 1))
    cfg = CYPointConfiguration(77, pts, pts, (0, 1, 2), False)

    class _DummyScorer:
        def score_single_face_mutations(
            self,
            configuration,
            parent_restrictions,
            mutations,
            extra_restrictions=None,
            *,
            return_delta_emb=False,
            emb_mode=None,
            return_raw_score=False,
        ):
            if parent_restrictions == "RAISE":
                raise ValueError("bad restrictions")
            n = len(mutations) + (len(extra_restrictions) if extra_restrictions else 0)
            sc = np.arange(n, dtype=np.float64) + float(configuration.index)
            sd = np.zeros(n, dtype=np.float64)
            return sc, sd, None

    server = eval_befs._MultiGpuScorerServer([0])
    try:
        key = (("dummy.pt",), "cuda:0")
        server._scorers[key] = _DummyScorer()
        server._scorer_locks[key] = threading.Lock()
        monkeypatch.setattr(eval_befs, "_WORKER_SCORE_ENDPOINT", (server.address, server.authkey))
        monkeypatch.setattr(eval_befs, "_WORKER_SCORE_CLIENT", None)
        eval_befs._WORKER_SENT_CONFIGS.clear()

        proxy = eval_befs._RemoteGpuScorer(("dummy.pt",), "cuda:0")
        sc1, sd1, fe1 = proxy.score_single_face_mutations(cfg, (), [(0, ((0, 1, 2),)), (1, ((0, 1, 2),))])
        sc2, sd2, fe2 = proxy.score_single_face_mutations(cfg, (), [(0, ((0, 1, 2),))])
        assert np.array_equal(sc1, np.array([77.0, 78.0]))
        assert np.array_equal(sc2, np.array([77.0]))
        assert fe1 is None and fe2 is None

        with pytest.raises(RuntimeError, match="bad restrictions"):
            proxy.score_single_face_mutations(cfg, "RAISE", [])
    finally:
        eval_befs._close_worker_resources()
        server.close()


def test_gpu_worker_flock_slot_recycling_under_max_tasks_per_child_one(tmp_path):
    """OS flock GPU slots must recycle across os._exit worker exits without deadlocking max_tasks_per_child=1."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import sys

    scripts_dir = str(REPO_ROOT / "eval" / "sweep" / "multi_objective_prior_20261129" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_befs

    locks = []
    for idx, gid in enumerate((0, 1)):
        p = tmp_path / f"slot_{idx}_gpu_{gid}.lock"
        p.touch()
        locks.append((str(p), gid))

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=ctx,
        initializer=eval_befs._init_gpu_worker,
        initargs=(tuple(locks), None, 0, 2.0),
        max_tasks_per_child=1,
    ) as pool:
        futs = [pool.submit(eval_befs._warmup_rollout_worker, i) for i in range(6)]
        results = [f.result(timeout=60) for f in futs]
    assert results == [0, 1, 2, 3, 4, 5]


def test_decode_batch_safe_preserves_exact_failure_query_index_and_rejections():
    """Decode exceptions in prefetch_decode_dnas must defer to the exact serial candidate index."""
    from eval.algorithm.face_mutation import FaceMutationBeFS
    from mdp.cy_state_record import CYPointConfiguration, CyStateRecord

    pts = ((0, 0), (1, 0), (0, 1))
    cfg = CYPointConfiguration(902, pts, pts, (0, 1, 2), False, two_face_labels=((0, 1, 2),))
    init_state = CyStateRecord(cfg, frozenset({(0, 1, 2)}), "two_neighbors", True, True)

    # Candidate DNA (3,) will fail decode_simplices with ValueError; (1,) is infeasible (None); others succeed.
    class _FakeEncoding:
        def __init__(self):
            self.configuration = cfg
            self.bounds = ((0, 5),)
            self.initial_dna = {init_state.key: (0,)}
            self.metadata = {
                "polytope_index": 902,
                "codebook_sha256": "deadbeef",
                "bounds": self.bounds,
                "face_triangulations": [[((0, 1, 2),)] * 6],
            }

        def decode_simplices(self, dna):
            v = int(dna[0])
            if v == 1:
                return None
            if v == 3:
                raise ValueError("synthetic decode regularity failure on dna=(3,)")
            return ((0, 1, v + 2),)

        def decode(self, dna, initial):
            dna_t = tuple(int(x) for x in dna)
            if dna_t == (0,):
                return initial
            simps = self.decode_simplices(dna_t)
            if simps is None:
                return None
            return CyStateRecord(cfg, frozenset(simps), initial.neighbor_mode, True, True)

    class _FakeDecodePool:
        def __init__(self, num_workers: int, enc: _FakeEncoding):
            self.num_workers = num_workers
            self._enc = enc

        def imap(self, _fn, requests, chunksize=1):
            for req in requests:
                op = req["operation"]
                if op == "decode_dna_batch":
                    safe = bool(req.get("safe", False))
                    out = []
                    for d in req["dnas"]:
                        dt = tuple(int(x) for x in d)
                        if safe:
                            try:
                                out.append((True, self._enc.decode_simplices(dt)))
                            except Exception:
                                out.append((False, None))
                        else:
                            out.append(self._enc.decode_simplices(dt))
                    yield out
                elif op == "objective_safe":
                    yield (True, 5.0)
                elif op == "objective":
                    yield 5.0
                else:
                    raise AssertionError(f"Unexpected op {op}")

    def _run_case(num_workers: int):
        enc = _FakeEncoding()
        pool = _FakeDecodePool(num_workers, enc)
        engine = CYRandomRolloutEngine(
            base_states={init_state.key: init_state},
            initial_states=[init_state],
            polytope_by_index={902: cfg},
            include_points_interior_to_facets=False,
            neighbor_mode="two_neighbors",
            transition_pool=pool,
            cache_budget_bytes=4 * 1024 * 1024,
        )
        algo = FaceMutationBeFS(mutations_per_parent=5, encoding=enc)
        q_events = []
        exp_events = []
        try:
            with pytest.raises(RuntimeError, match="synthetic decode regularity failure") as exc_info:
                run_rollout(
                    init_state,
                    algo,
                    engine,
                    objective_function=lambda s: engine.objective_value(s, "max_kcup"),
                    objective_goal="max",
                    objective_budget=20,
                    seed=42,
                    objective_name="max_kcup",
                    on_query=q_events.append,
                    on_expansion=exp_events.append,
                )
            return str(exc_info.value), q_events, exp_events
        finally:
            engine.close()

    err_ser, q_ser, exp_ser = _run_case(num_workers=1)
    err_par, q_par, exp_par = _run_case(num_workers=3)
    assert err_par == err_ser
    assert q_par == q_ser
    assert exp_par == exp_ser
    # Also verify list[int] DNA hits cache identically to tuple[int, ...]
    assert len(exp_par) == 1 and exp_par[0]["status"] == "failed"

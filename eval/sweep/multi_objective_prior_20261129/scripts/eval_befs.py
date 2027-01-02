"""Phase 2: Live Search Evaluation Engine for any CY objective (held-out in-scale & zero-shot OOD)."""

from __future__ import annotations

import argparse
import atexit
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import gc
import hashlib
import json
import math
import multiprocessing as mp
import multiprocessing.connection as mp_conn
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

os.environ.setdefault("CYTOOLS_NO_UPDATE_CHECK", "1")
for _thr_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_thr_var, "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.config import derive_seed  # noqa: E402
from obj_common import (  # noqa: E402
    STUDY_DIR, get_objective_spec, make_reward_and_objective, wait_for_ram_cushion,
)

CURVE_BUDGETS = (0, 50, 100, 250, 500, 1000)

_WORKER_SCORERS: dict[tuple[str, ...], object] = {}
_WORKER_GPU: int | None = None
_WORKER_SLOT_FILE: object | None = None
_WORKER_SCORE_ENDPOINT: tuple[str, bytes] | None = None
_WORKER_SCORE_CLIENT: mp_conn.Connection | None = None
_WORKER_SENT_CONFIGS: set[int] = set()
_WORKER_TRANSITION_POOL: object | None = None
_WORKER_TRANSITION_POOL_KEY: tuple[int, float] | None = None
_FORBIDDEN_PHYSICAL_GPU = 7


def _set_single_thread_worker() -> None:
    os.environ.setdefault("CYTOOLS_NO_UPDATE_CHECK", "1")
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[var] = "1"
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].set_num_threads(1)
        except Exception:
            pass


def _resolve_safe_gpu_indices(requested_gpu_ids: list[int] | None) -> list[int]:
    """Validate GPU 7 exclusion and map physical GPU IDs 1-to-1 to logical CUDA indices."""
    if requested_gpu_ids is not None:
        req = [int(g) for g in requested_gpu_ids]
        if not req:
            raise ValueError("--gpu-ids must specify at least one GPU.")
        if _FORBIDDEN_PHYSICAL_GPU in req or any(g < 0 for g in req):
            raise ValueError(
                f"Invalid --gpu-ids {req}: physical GPU 7 and negative IDs are strictly forbidden."
            )
        if len(set(req)) != len(req):
            raise ValueError(f"Duplicate physical GPU IDs in --gpu-ids {req}; use --gpu-workers-per-gpu instead.")
    else:
        req = None

    raw_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_cvd is None or raw_cvd.strip().lower() == "all":
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6"
        visible = [0, 1, 2, 3, 4, 5, 6]
    elif raw_cvd.strip() == "":
        raise ValueError("CUDA_VISIBLE_DEVICES is empty while GPU evaluation was requested.")
    else:
        visible = [int(tok.strip()) for tok in raw_cvd.split(",") if tok.strip()]
        if not visible:
            raise ValueError("CUDA_VISIBLE_DEVICES contains no valid GPU indices.")
        if _FORBIDDEN_PHYSICAL_GPU in visible or any(v < 0 for v in visible):
            raise ValueError(
                f"CUDA_VISIBLE_DEVICES={raw_cvd!r} includes forbidden GPU 7 or negative device IDs."
            )
        if len(set(visible)) != len(visible):
            raise ValueError(f"CUDA_VISIBLE_DEVICES={raw_cvd!r} contains duplicate physical GPU IDs.")

    if req is None:
        req = list(visible)

    logical_ids = []
    for gid in req:
        if gid not in visible:
            raise ValueError(
                f"Requested physical GPU {gid} is not present in CUDA_VISIBLE_DEVICES={visible}."
            )
        logical_ids.append(visible.index(gid))
    return logical_ids


def _configure_device_environment(gpu_ids: list[int] | None, *, surrogate_cpu: bool) -> list[int]:
    """Configure and validate CUDA device visibility for either GPU or --surrogate-cpu runs."""
    if surrogate_cpu:
        if gpu_ids is not None and (_FORBIDDEN_PHYSICAL_GPU in gpu_ids or any(int(g) < 0 for g in gpu_ids)):
            raise ValueError(
                f"Invalid --gpu-ids {gpu_ids}: physical GPU 7 and negative IDs are strictly forbidden."
            )
        # Mask all CUDA devices so CPU workers loading Torch checkpoints never probe physical GPU 7.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return []
    return _resolve_safe_gpu_indices(gpu_ids)


def _close_worker_resources() -> None:
    global _WORKER_GPU, _WORKER_SLOT_FILE, _WORKER_TRANSITION_POOL, _WORKER_TRANSITION_POOL_KEY, _WORKER_SCORE_CLIENT
    if _WORKER_SCORE_CLIENT is not None:
        try:
            _WORKER_SCORE_CLIENT.close()
        except Exception:
            pass
        _WORKER_SCORE_CLIENT = None
    _WORKER_SENT_CONFIGS.clear()
    if _WORKER_TRANSITION_POOL is not None:
        try:
            _WORKER_TRANSITION_POOL.shutdown()
        except Exception:
            pass
        _WORKER_TRANSITION_POOL = None
        _WORKER_TRANSITION_POOL_KEY = None
    if _WORKER_SLOT_FILE is not None:
        try:
            fcntl.flock(_WORKER_SLOT_FILE.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            _WORKER_SLOT_FILE.close()
        except Exception:
            pass
        _WORKER_SLOT_FILE = None
    _WORKER_GPU = None


def _get_worker_transition_pool(num_workers: int, memory_budget_gb: float):
    global _WORKER_TRANSITION_POOL, _WORKER_TRANSITION_POOL_KEY
    from mdp.cy_rollout import create_transition_pool

    key = (max(1, int(num_workers)), float(memory_budget_gb))
    if _WORKER_TRANSITION_POOL is not None and _WORKER_TRANSITION_POOL_KEY == key:
        try:
            _WORKER_TRANSITION_POOL.check_memory()
            return _WORKER_TRANSITION_POOL
        except Exception:
            try:
                _WORKER_TRANSITION_POOL.shutdown()
            except Exception:
                pass
            _WORKER_TRANSITION_POOL = None
            _WORKER_TRANSITION_POOL_KEY = None
    if _WORKER_TRANSITION_POOL is not None:
        try:
            _WORKER_TRANSITION_POOL.shutdown()
        except Exception:
            pass
    _WORKER_TRANSITION_POOL = create_transition_pool(
        num_workers=key[0],
        memory_budget_gb=key[1],
    )
    _WORKER_TRANSITION_POOL_KEY = key
    return _WORKER_TRANSITION_POOL


class _RemoteGpuScorer:
    """Zero-Torch worker proxy forwarding batch surrogate scoring to the coordinator GPU server."""

    def __init__(self, ckpts: tuple[str, ...], device_str: str) -> None:
        self.ckpts = tuple(str(p) for p in ckpts)
        self.device_str = str(device_str)

    def score_single_face_mutations(
        self,
        configuration,
        parent_restrictions,
        mutations,
        extra_restrictions=None,
        *,
        return_delta_emb: bool = False,
        emb_mode: str | None = None,
        return_raw_score: bool = False,
    ):
        global _WORKER_SCORE_CLIENT
        if _WORKER_SCORE_ENDPOINT is None:
            raise RuntimeError("Remote GPU scorer endpoint is not configured in this worker.")
        if _WORKER_SCORE_CLIENT is None:
            addr, authkey = _WORKER_SCORE_ENDPOINT
            _WORKER_SCORE_CLIENT = mp_conn.Client(addr, family="AF_UNIX", authkey=authkey)
        cfg_idx = int(configuration.index)
        cfg_obj = None if cfg_idx in _WORKER_SENT_CONFIGS else configuration
        _WORKER_SCORE_CLIENT.send((
            self.ckpts,
            self.device_str,
            cfg_idx,
            cfg_obj,
            parent_restrictions,
            mutations,
            extra_restrictions,
            bool(return_delta_emb),
            emb_mode,
            bool(return_raw_score),
        ))
        status, payload = _WORKER_SCORE_CLIENT.recv()
        if status != "ok":
            raise RuntimeError(f"Coordinator GPU scorer failed on {self.device_str}: {payload}")
        _WORKER_SENT_CONFIGS.add(cfg_idx)
        return payload


class _MultiGpuScorerServer:
    """Centralized multi-GPU surrogate inference server avoiding N-way Torch NFS imports."""

    def __init__(self, logical_gpu_ids: list[int], initial_configs: dict[int, object] | None = None) -> None:
        self.logical_gpu_ids = list(logical_gpu_ids)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="cyjump_gpu_")
        self.address = str(Path(self._tmpdir.name) / "scorer.sock")
        self.authkey = os.urandom(32)
        self._listener = mp_conn.Listener(self.address, family="AF_UNIX", authkey=self.authkey)
        self._closed = threading.Event()
        self._meta_lock = threading.Lock()
        self._configurations: dict[int, object] = dict(initial_configs or {})
        self._scorers: dict[tuple[tuple[str, ...], str], object] = {}
        self._scorer_locks: dict[tuple[tuple[str, ...], str], threading.Lock] = {}
        self._accept_thread = threading.Thread(target=self._accept_loop, name="cyjump_gpu_accept", daemon=True)
        self._accept_thread.start()

    def _get_locked_scorer(self, ckpts: tuple[str, ...], device_str: str):
        key = (tuple(ckpts), str(device_str))
        with self._meta_lock:
            lock = self._scorer_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._scorer_locks[key] = lock
        with lock:
            scorer = self._scorers.get(key)
            if scorer is None:
                from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer

                scorer = SurrogateEnsembleScorer(list(ckpts), device=device_str)
                self._scorers[key] = scorer
        return scorer, lock

    def preload(self, ckpt_tuples: list[tuple[str, ...]], active_gpu_ids: list[int]) -> None:
        if not ckpt_tuples or not active_gpu_ids:
            return
        import torch

        torch.set_num_threads(1)
        for ckpts in dict.fromkeys(ckpt_tuples):
            for gid in dict.fromkeys(active_gpu_ids):
                self._get_locked_scorer(ckpts, f"cuda:{gid}")

    def _handle_client(self, conn: mp_conn.Connection) -> None:
        local_configs: dict[int, object] = {}
        try:
            while not self._closed.is_set():
                msg = conn.recv()
                (
                    ckpts,
                    device_str,
                    cfg_idx,
                    cfg_obj,
                    parent_restrictions,
                    mutations,
                    extra_restrictions,
                    return_delta_emb,
                    emb_mode,
                    return_raw_score,
                ) = msg
                try:
                    if cfg_obj is not None:
                        local_configs[int(cfg_idx)] = cfg_obj
                        with self._meta_lock:
                            self._configurations[int(cfg_idx)] = cfg_obj
                    configuration = local_configs.get(int(cfg_idx))
                    if configuration is None:
                        with self._meta_lock:
                            configuration = self._configurations[int(cfg_idx)]
                        local_configs[int(cfg_idx)] = configuration
                    scorer, lock = self._get_locked_scorer(ckpts, device_str)
                    with lock:
                        out = scorer.score_single_face_mutations(
                            configuration,
                            parent_restrictions,
                            mutations,
                            extra_restrictions=extra_restrictions,
                            return_delta_emb=return_delta_emb,
                            emb_mode=emb_mode,
                            return_raw_score=return_raw_score,
                        )
                    conn.send(("ok", out))
                except BaseException as exc:
                    conn.send(("err", f"{type(exc).__name__}: {exc}"))
        except (EOFError, OSError, BrokenPipeError, ConnectionResetError):
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _accept_loop(self) -> None:
        while not self._closed.is_set():
            try:
                conn = self._listener.accept()
            except (OSError, EOFError):
                break
            t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
            t.start()

    def close(self) -> None:
        self._closed.set()
        try:
            self._listener.close()
        except Exception:
            pass
        try:
            self._tmpdir.cleanup()
        except Exception:
            pass


def _acquire_gpu_slot_lock(gpu_slots: Sequence[tuple[str, int]], timeout_sec: float = 30.0) -> tuple[object, int]:
    """Acquire an exclusive non-inheritable OS flock on one GPU worker slot file.

    Linux releases ``flock`` automatically when the process terminates (including ``os._exit``
    under ``max_tasks_per_child`` or unexpected ``SIGKILL``), preventing token depletion deadlocks.
    """
    deadline = time.monotonic() + float(timeout_sec)
    while True:
        for lock_path, gid in gpu_slots:
            fh = open(lock_path, "a+", encoding="utf-8")
            os.set_inheritable(fh.fileno(), False)
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh, int(gid)
            except BlockingIOError:
                fh.close()
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting {timeout_sec:g}s for a free GPU worker slot.")
        time.sleep(0.01)


def _init_gpu_worker(
    gpu_slots_or_queue,
    score_endpoint: tuple[str, bytes] | None = None,
    transition_workers: int = 1,
    pool_mem_gb: float = 16.0,
) -> None:
    global _WORKER_GPU, _WORKER_SLOT_FILE, _WORKER_SCORE_ENDPOINT
    _set_single_thread_worker()
    atexit.register(_close_worker_resources)
    if hasattr(gpu_slots_or_queue, "get"):
        _WORKER_GPU = int(gpu_slots_or_queue.get())
        gpu_slots_or_queue.put(_WORKER_GPU)
    else:
        _WORKER_SLOT_FILE, _WORKER_GPU = _acquire_gpu_slot_lock(gpu_slots_or_queue)
    _WORKER_SCORE_ENDPOINT = score_endpoint
    from core.cytools_config import configure_cytools

    configure_cytools(worker=True)
    if transition_workers >= 1:
        _get_worker_transition_pool(transition_workers, pool_mem_gb)


def _init_cpu_worker(transition_workers: int = 0, pool_mem_gb: float = 16.0) -> None:
    _set_single_thread_worker()
    atexit.register(_close_worker_resources)
    from core.cytools_config import configure_cytools

    configure_cytools(worker=True)
    if transition_workers >= 1:
        _get_worker_transition_pool(transition_workers, pool_mem_gb)


def _warmup_rollout_worker(_idx: int) -> int:
    from mdp.cy_geometry_worker import execute_geometry_request

    if _WORKER_TRANSITION_POOL is not None:
        n_w = max(1, int(getattr(_WORKER_TRANSITION_POOL, "num_workers", 1)))
        list(
            _WORKER_TRANSITION_POOL.imap(
                execute_geometry_request,
                [{"operation": "cache_stats"} for _ in range(n_w)],
            )
        )
    return int(_idx)


def _build_collection_row_worker(row: dict) -> dict:
    from mdp.cy_geometry_worker import execute_geometry_request

    return execute_geometry_request({
        "operation": "build_collection",
        "row": row,
        "include_points_interior_to_facets": False,
        "neighbor_mode": "two_neighbors",
        "two_face_state": False,
        "include_two_face_metadata": True,
    })


def _precompute_all_codebooks(
    pending_polys: list[dict],
    *,
    num_starts: int,
    seed: int,
    max_workers: int,
    mp_context,
    compute_encodings: bool = True,
) -> tuple[dict[int, dict], dict[int, dict]]:
    """Precompute initial collections and exact CyoptEncoding codebooks in one shared worker pool."""
    from eval.algorithm.cyopt_ga import precompute_codebooks_parallel

    trimmed_rows = [{**r, "frst_list": r["frst_list"][:num_starts]} for r in pending_polys]
    with ProcessPoolExecutor(
        max_workers=max(1, int(max_workers)),
        mp_context=mp_context,
        initializer=_init_cpu_worker,
    ) as pre_pool:
        built_results = list(pre_pool.map(_build_collection_row_worker, trimmed_rows))
        prebuilt_cols: dict[int, dict] = {}
        by_p: dict[int, list] = {}
        for result in built_results:
            configuration = result["configuration"]
            p_idx = int(configuration.index)
            state_map = {}
            for st in result["base_states"]:
                st.configuration = configuration
                state_map.setdefault(st.key, st)
            starts = [state_map[k] for k in result["initial_keys"]][:num_starts]
            by_p[p_idx] = starts
            prebuilt_cols[p_idx] = {
                "configuration": configuration,
                "base_states": tuple(state_map.values()),
                "initial_keys": tuple(result["initial_keys"]),
            }

        if not compute_encodings:
            return {}, prebuilt_cols

        poly_inputs = []
        for r in pending_polys:
            p_idx = int(r["polytope_index"])
            starts = by_p.get(p_idx, [])
            if starts:
                poly_inputs.append((starts, derive_seed(seed, "cyopt_encoding", p_idx)))

        codebooks = precompute_codebooks_parallel(
            poly_inputs,
            executor=pre_pool,
            max_points=12,
            samples=1000,
        )
        return codebooks, prebuilt_cols


def _get_scorer(ckpts: tuple[str, ...], device_str: str):
    if _WORKER_SCORE_ENDPOINT is not None and device_str.startswith("cuda:"):
        key = ("remote", *ckpts, device_str)
        scorer = _WORKER_SCORERS.get(key)
        if scorer is None:
            scorer = _RemoteGpuScorer(ckpts, device_str)
            _WORKER_SCORERS[key] = scorer
        return scorer
    key = (*ckpts, device_str)
    scorer = _WORKER_SCORERS.get(key)
    if scorer is None:
        from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer

        scorer = SurrogateEnsembleScorer(list(ckpts), device=device_str)
        _WORKER_SCORERS[key] = scorer
    return scorer


def _compute_symdiff(dna_a: tuple[int, ...] | list[int], dna_b: tuple[int, ...] | list[int],
                     expected_sets: tuple) -> int:
    sd = 0
    for pos, (a, b) in enumerate(zip(dna_a, dna_b)):
        if a != b:
            sd += len(expected_sets[pos][a] ^ expected_sets[pos][b])
    return sd


def build_default_specs(ckpt_dir: Path) -> list[dict]:
    ckpts = [str((ckpt_dir / f"r2_v2_s{s}.pt").resolve()) for s in (0, 1, 2)]
    return [
        {"name": "cyopt_ga_cached", "kind": "cyopt_ga_cached"},
        {"name": "face_mutation_befs", "kind": "face_mutation_befs", "mutations_per_parent": 16},
        {
            "name": "r2_top_m", "kind": "surrogate",
            "pool_size": 128, "mutations_per_parent": 16,
            "selection_rule": "top_m", "crossover_fraction": 0.0, "feas_prefilter": False,
            "checkpoints": ckpts,
        },
        {
            "name": "surrogate_befs_r2_ens3", "kind": "surrogate",
            "pool_size": 128, "mutations_per_parent": 16,
            "selection_rule": "top_m_plus_rand", "rand_safeguard": 2,
            "crossover_fraction": 0.0, "feas_prefilter": False,
            "checkpoints": ckpts,
        },
        {
            "name": "r2_dpp_map", "kind": "surrogate",
            "pool_size": 128, "mutations_per_parent": 16,
            "selection_rule": "dpp", "dpp_lambda": 1.0, "dpp_sigma": 0.7, "dpp_orth_score": False,
            "crossover_fraction": 0.0, "feas_prefilter": False,
            "checkpoints": ckpts,
        },
    ]


def _materialize_prebuilt_collection(prebuilt: dict, pool):
    from mdp.cy_graph import CYRolloutCollection
    from mdp.cy_state_record import CyStateRecord

    configuration = prebuilt["configuration"]
    base_states = {}
    for st in prebuilt["base_states"]:
        fresh = CyStateRecord(
            configuration,
            st.simplices,
            st.neighbor_mode,
            st.is_frst,
            st.is_target,
        )
        base_states[fresh.key] = fresh
    initial_states = [base_states[k] for k in prebuilt["initial_keys"] if k in base_states]
    return CYRolloutCollection(
        base_states=base_states,
        initial_states=initial_states,
        polytope_by_index={configuration.index: configuration},
        vertices_by_polytope={configuration.index: configuration.input_vertices},
        polytope_indices=[configuration.index],
        transition_pool=pool,
        owns_transition_pool=False,
    )


def _run_poly_algo(payload: tuple) -> list[dict]:
    prebuilt_col = None
    if len(payload) == 7:
        objective_name, row, num_starts, budget, seed, spec, target_start = payload
        transition_workers = 1
        precomputed_meta = None
        pool_mem_gb = 16.0
        min_ram_free_gb = 36.0
        hard_abort_ram_gb = 24.0
    elif len(payload) == 12:
        (
            objective_name, row, num_starts, budget, seed, spec, target_start,
            transition_workers, precomputed_meta, pool_mem_gb, min_ram_free_gb, hard_abort_ram_gb,
        ) = payload
    else:
        (
            objective_name, row, num_starts, budget, seed, spec, target_start,
            transition_workers, precomputed_meta, prebuilt_col,
            pool_mem_gb, min_ram_free_gb, hard_abort_ram_gb,
        ) = payload
    _set_single_thread_worker()
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from eval.algorithm import get_algorithm
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import CyoptGACachedAlgorithm, SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection

    algo_name = spec["name"]
    kind = spec["kind"]
    p_idx = int(row["polytope_index"])
    wait_for_ram_cushion(
        min_ram_free_gb, hard_abort_gb=hard_abort_ram_gb, label=f"eval {objective_name} {algo_name} p={p_idx}"
    )
    row_trim = {**row, "frst_list": row["frst_list"][:num_starts]}

    reward, objective_fn, obj_spec = make_reward_and_objective(objective_name)
    goal = obj_spec["goal"]
    to_u = obj_spec["raw_to_utility"]

    pool = _get_worker_transition_pool(
        num_workers=max(1, int(transition_workers)),
        memory_budget_gb=float(pool_mem_gb),
    )
    if prebuilt_col is not None:
        col = _materialize_prebuilt_collection(prebuilt_col, pool)
    else:
        col = build_cy_rollout_collection(
            [row_trim], include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
    starts = [st for st in col.initial_states if st.point_config_index == p_idx][:num_starts]
    engine = CYRandomRolloutEngine(
        collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
        reward_function=reward, state_cache_mode="lru", max_hot_states=2000, transition_pool=pool,
    )
    try:

        if precomputed_meta is not None:
            encoding = CyoptEncoding.from_precomputed(
                starts[0].configuration, precomputed_meta, starts=starts
            )
        else:
            encoding = CyoptEncoding(
                starts, seed=derive_seed(seed, "cyopt_encoding", p_idx), max_points=12, samples=1000,
            )
        expected_sets = encoding._rt_expected_sets

        scorer = None
        if kind == "surrogate":
            device_str = f"cuda:{_WORKER_GPU}" if _WORKER_GPU is not None else "cpu"
            ckpts = (spec["checkpoint"],) if "checkpoint" in spec else tuple(spec["checkpoints"])
            scorer = _get_scorer(ckpts, device_str)

        results = []
        for s_idx, st in enumerate(starts):
            if target_start is not None and s_idx != int(target_start):
                continue
            r_seed = derive_seed(seed, "rollout", spec.get("rollout_seed_name", algo_name), p_idx, s_idx)
            if kind == "cyopt_ga_cached":
                algo = CyoptGACachedAlgorithm(
                    population_size=50, mutation_rate=0.1, elitism=1, max_stalled_generations=20,
                )
                algo.encoding = encoding
            elif kind == "face_mutation_befs":
                algo = get_algorithm("face_mutation_befs", mutations_per_parent=spec.get("mutations_per_parent", 16))
                algo.encoding = encoding
            elif kind in ("surrogate", "random_pool", "exact_score"):
                algo = SurrogateFaceBeFS(
                    name=algo_name,
                    mutations_per_parent=spec.get("mutations_per_parent", 16),
                    pool_size=spec.get("pool_size", 128),
                    mode=kind,
                    selection_rule=spec.get("selection_rule", "top_m"),
                    ucb_beta=spec.get("ucb_beta", 0.5),
                    rand_safeguard=spec.get("rand_safeguard", 2),
                    softmax_temp=spec.get("softmax_temp", 0.5),
                    pl_ess_mult=spec.get("pl_ess_mult", 2.0),
                    dpp_lambda=spec.get("dpp_lambda", 1.0),
                    dpp_sigma=spec.get("dpp_sigma", 0.7),
                    dpp_orth_score=spec.get("dpp_orth_score", False),
                    face_cap=spec.get("face_cap", 1),
                    crossover_fraction=spec.get("crossover_fraction", 0.0),
                    crossover_cap=spec.get("crossover_cap", None),
                    init_seed_count=spec.get("init_seed_count", 0),
                    init_seed_pool_size=spec.get("init_seed_pool_size", 128),
                    feas_prefilter=spec.get("feas_prefilter", False),
                    online_mode=spec.get("online_mode", "none"),
                    online_lam_beta=spec.get("online_lam_beta", 0.05),
                    online_lam_w=spec.get("online_lam_w", 0.25),
                    online_lam_b=spec.get("online_lam_b", 0.50),
                    online_min_samples=spec.get("online_min_samples", 16),
                    utility_fn=to_u,
                    scorer=scorer,
                    encoding=encoding,
                )
            else:
                raise ValueError(f"Unknown algorithm kind: {kind!r}")

            curve_raw: dict[int, float] = {}
            curve_u: dict[int, float] = {}
            eval_dnas_by_gen: dict[int, list[tuple[int, ...]]] = {}
            score_secs: list[float] = []
            symdiffs_eval: list[int] = []
            seen_dnas: list[tuple[int, ...]] = []

            exact_expansions = []
            trace = None
            if spec.get("trace_dir"):
                trace = Path(spec["trace_dir"]) / algo_name / f"p{p_idx}_s{s_idx}.jsonl"
                trace.parent.mkdir(parents=True, exist_ok=True)
                trace.with_suffix(".partial").write_text("")

            def on_query(ev: dict) -> None:
                if ev.get("status") != "ok":
                    return
                if trace is not None:
                    rec = dict(version=1, query=ev["query_index"], objective=ev["objective"],
                               state_sha256=hashlib.sha256(ev["state_key"].encode()).hexdigest(),
                               dna=ev.get("dna", encoding.initial_dna[st.key]))
                    with trace.with_suffix(".partial").open("a") as stream:
                        print(json.dumps(rec, allow_nan=False), file=stream)
                    if rec["query"] == 1 or rec["query"] % 100 == 0:
                        print(f"[QUERY] {algo_name} p={p_idx} s={s_idx} q={rec['query']} t={time.perf_counter()-t0:.1f}", flush=True)
                if ev.get("is_initial"):
                    raw0 = float(ev["objective"])
                    curve_raw[0] = raw0
                    curve_u[0] = to_u(raw0)
                    return
                q = int(ev["query_index"])
                b_raw = float(ev["best_objective"])
                curve_raw[q] = b_raw
                curve_u[q] = to_u(b_raw)
                if "dna" in ev:
                    dna = tuple(ev["dna"])
                    seen_dnas.append(dna)
                    g_i = ev.get("generation_index")
                    if g_i is not None:
                        eval_dnas_by_gen.setdefault(int(g_i), []).append(dna)

            def on_expansion(ev: dict) -> None:
                if kind == "exact_score" and ev["status"] == "ok":
                    exact_expansions.append(algo.exact_expansion(ev))
                if "score_sec" in ev:
                    score_secs.append(float(ev["score_sec"]))
                g_i = ev.get("generation_index")
                if g_i is not None and "parent_dna" in ev:
                    pdna = ev["parent_dna"]
                    for dna in eval_dnas_by_gen.get(int(g_i), ()):
                        symdiffs_eval.append(_compute_symdiff(pdna, dna, expected_sets))

            t0 = time.perf_counter()
            res = run_rollout(
                st, algo, engine, objective_function=objective_fn, objective_goal=goal,
                batch_objective_function=(lambda states: engine.objective_values(states, objective_name)),
                objective_budget=budget, seed=r_seed, start_index=s_idx, objective_name=objective_name,
                on_query=on_query, on_expansion=on_expansion,
            )
            wall_sec = time.perf_counter() - t0

            assert res.budget_overshoot == 0, f"Budget overshoot on {algo_name} p={p_idx} s={s_idx}: {res.budget_overshoot}"
            if seen_dnas:
                assert len(seen_dnas) == len(set(seen_dnas)), f"Duplicate DNA in {algo_name} p={p_idx} s={s_idx}"

            if trace is not None:
                assert len(seen_dnas) == res.objective_queries == budget
                trace.with_suffix(".partial").replace(trace)
            dense_curve_raw, dense_curve_u = {}, {}
            last_raw = float(res.initial_objective)
            last_u = to_u(last_raw)
            for q in range(0, budget + 1):
                if q in curve_raw:
                    last_raw = curve_raw[q]
                    last_u = curve_u[q]
                if q in CURVE_BUDGETS or q == budget:
                    dense_curve_raw[str(q)] = last_raw
                    dense_curve_u[str(q)] = last_u

            if isinstance(algo, SurrogateFaceBeFS) and algo.candidate_log:
                feas_log = [c for c in algo.candidate_log if c.get("feasible")]
                sd_arr = np.array([c["face_symdiff"] for c in feas_log], dtype=float)
                by_gen_faces: dict[int, set[int]] = {}
                for c in feas_log:
                    if c.get("rank") is not None and c.get("face") is not None:
                        by_gen_faces.setdefault(int(c["generation_index"]), set()).add(int(c["face"]))
                mean_unique_faces = float(np.mean([len(s) for s in by_gen_faces.values()])) if by_gen_faces else None
            elif symdiffs_eval:
                sd_arr = np.array(symdiffs_eval, dtype=float)
                mean_unique_faces = None
            else:
                sd_arr = np.empty(0, dtype=float)
                mean_unique_faces = None

            init_raw = float(res.initial_objective)
            best_raw = float(res.best_objective)
            init_u = to_u(init_raw)
            best_u = to_u(best_raw)
            results.append({
                "objective": objective_name,
                "algorithm": algo_name,
                "polytope_index": p_idx,
                "start_index": s_idx,
                "seed": r_seed,
                "objective_queries": int(res.objective_queries),
                "budget_overshoot": int(res.budget_overshoot),
                "termination_reason": res.termination_reason,
                "init_raw": init_raw,
                "best_raw": best_raw,
                "init_utility": init_u,
                "best_utility": best_u,
                "gain_utility": best_u - init_u,
                "curve_raw": dense_curve_raw,
                "curve_utility": dense_curve_u,
                "wall_sec": round(wall_sec, 3),
                "score_sec": round(float(sum(score_secs)), 3),
                "symdiff_p50": float(np.median(sd_arr)) if len(sd_arr) else None,
                "symdiff_p90": float(np.percentile(sd_arr, 90)) if len(sd_arr) else None,
                "mean_unique_faces_per_gen": round(mean_unique_faces, 3) if mean_unique_faces is not None else None,
            })
            if trace is not None:
                results[-1]["codebook_sha256"] = encoding.metadata["codebook_sha256"]
                results[-1]["expansions"] = res.expansion_count
            if kind == "exact_score":
                results[-1]["exact_expansions"] = exact_expansions
        return results
    finally:
        engine.close()
        gc.collect()


def summarize_benchmark(objective_name: str, rows: list[dict], specs: list[dict], budget: int, baseline_names: list[str]) -> dict:
    spec_obj = get_objective_spec(objective_name)
    by_algo: dict[str, list[dict]] = {}
    for r in rows:
        by_algo.setdefault(r["algorithm"], []).append(r)

    def _cluster_boot_diff(vals_a: list[float], vals_b: list[float] | None, pids: list[int], n_boot: int = 2000, seed: int = 0) -> dict:
        a = np.asarray(vals_a, dtype=np.float64)
        arr = a if vals_b is None else (a - np.asarray(vals_b, dtype=np.float64))
        uniq = sorted(set(pids))
        p_arr = np.asarray(pids, dtype=np.int64)
        idx_by_p = [np.nonzero(p_arr == q)[0] for q in uniq]
        sums = np.array([arr[idx].sum() for idx in idx_by_p], dtype=np.float64)
        cnts = np.array([len(idx) for idx in idx_by_p], dtype=np.float64)
        mean = float(arr.mean())
        if len(uniq) <= 1:
            return {"mean": mean, "ci_low": mean, "ci_high": mean}
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        bmeans = sums[draws].sum(axis=1) / np.maximum(cnts[draws].sum(axis=1), 1.0)
        lo, hi = np.percentile(bmeans, [2.5, 97.5])
        return {"mean": mean, "ci_low": float(lo), "ci_high": float(hi)}

    keyed: dict[str, dict[tuple[int, int], dict]] = {
        a: {(r["polytope_index"], r["start_index"]): r for r in lst}
        for a, lst in by_algo.items()
    }
    common_keys = sorted(set.intersection(*(set(m.keys()) for m in keyed.values())))
    pids = [k[0] for k in common_keys]

    summary = {
        "objective": objective_name,
        "goal": spec_obj["goal"],
        "raw_label": spec_obj["raw_label"],
        "utility_label": spec_obj["utility_label"],
        "n_starts": len(common_keys),
        "n_polytopes": len(set(pids)),
        "budget": budget,
        "methods": {},
    }
    ck_points = sorted({q for q in CURVE_BUDGETS if q <= budget} | {budget})

    for sp in specs:
        name = sp["name"]
        if name not in keyed:
            continue
        recs = [keyed[name][k] for k in common_keys]
        best_raw = [r["best_raw"] for r in recs]
        best_u = [r["best_utility"] for r in recs]
        gain_u = [r["gain_utility"] for r in recs]
        curve_raw = {
            str(q): _cluster_boot_diff([r["curve_raw"][str(q)] for r in recs], None, pids, seed=q)
            for q in ck_points
        }
        curve_u = {
            str(q): _cluster_boot_diff([r["curve_utility"][str(q)] for r in recs], None, pids, seed=q)
            for q in ck_points
        }
        sds50 = [r["symdiff_p50"] for r in recs if r.get("symdiff_p50") is not None]
        sds90 = [r["symdiff_p90"] for r in recs if r.get("symdiff_p90") is not None]
        ufaces = [r["mean_unique_faces_per_gen"] for r in recs if r.get("mean_unique_faces_per_gen") is not None]

        vs_baselines = {}
        for bname in baseline_names:
            if bname not in keyed or bname == name:
                continue
            brecs = [keyed[bname][k] for k in common_keys]
            bu = [r["best_utility"] for r in brecs]
            diff_u = _cluster_boot_diff(best_u, bu, pids, seed=17)
            diff_raw = _cluster_boot_diff(best_raw, [r["best_raw"] for r in brecs], pids, seed=19)
            wins = sum(1 for x, y in zip(best_u, bu) if x - y > 1e-6)
            ties = sum(1 for x, y in zip(best_u, bu) if abs(x - y) <= 1e-6)
            losses = len(best_u) - wins - ties
            pw, pt, pl = 0, 0, 0
            for p in sorted(set(pids)):
                mx = np.mean([x for x, q in zip(best_u, pids) if q == p])
                my = np.mean([y for y, q in zip(bu, pids) if q == p])
                if mx - my > 1e-6:
                    pw += 1
                elif abs(mx - my) <= 1e-6:
                    pt += 1
                else:
                    pl += 1
            vs_baselines[bname] = {
                "utility_diff": diff_u,
                "raw_diff": diff_raw,
                "start_wtl": [wins, ties, losses],
                "poly_wtl": [pw, pt, pl],
            }

        summary["methods"][name] = {
            "best_raw": _cluster_boot_diff(best_raw, None, pids, seed=1),
            "best_utility": _cluster_boot_diff(best_u, None, pids, seed=2),
            "gain_utility": _cluster_boot_diff(gain_u, None, pids, seed=3),
            "curve_raw": curve_raw,
            "curve_utility": curve_u,
            "mean_queries": float(np.mean([r["objective_queries"] for r in recs])),
            "mean_wall_sec": float(np.mean([r["wall_sec"] for r in recs])),
            "mean_score_sec": float(np.mean([r["score_sec"] for r in recs])),
            "symdiff_p50": float(np.mean(sds50)) if sds50 else None,
            "symdiff_p90": float(np.mean(sds90)) if sds90 else None,
            "mean_unique_faces_per_gen": float(np.mean(ufaces)) if ufaces else None,
            "vs": vs_baselines,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", required=True)
    parser.add_argument("--samples-file", required=True)
    parser.add_argument("--ckpt-dir", required=False)
    parser.add_argument("--specs-json", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-polytopes", type=int, default=20)
    parser.add_argument("--num-starts", type=int, default=2)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu-workers", type=int, default=20)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=None,
                        help="Physical GPU IDs to target (defaults to CUDA_VISIBLE_DEVICES or healthy GPUs 0..6).")
    parser.add_argument("--gpu-workers-per-gpu", type=int, default=2)
    parser.add_argument("--transition-workers", type=int, default=4,
                        help="Intra-rollout geometry worker processes per rollout task.")
    parser.add_argument("--max-total-cpu-cores", type=int, default=68,
                        help="Hard cap on total active geometry worker processes (<80%% of 88 cores).")
    parser.add_argument("--transition-pool-mem-gb", type=float, default=16.0,
                        help="Per-rollout ManagedProcessPool memory budget in GiB.")
    parser.add_argument("--min-ram-free-gb", type=float, default=36.0)
    parser.add_argument("--hard-abort-ram-gb", type=float, default=24.0)
    parser.add_argument("--no-precompute-encodings", action="store_true",
                        help="Disable parallel once-per-polytope CyoptEncoding precomputation.")
    parser.add_argument("--max-tasks-per-child", type=int, default=0,
                        help="Optional rollout-worker recycle interval (0 keeps supervised pools persistent).")
    parser.add_argument("--per-start-tasks", action="store_true")
    parser.add_argument("--surrogate-cpu", action="store_true")
    parser.add_argument("--baselines", nargs="+", default=["face_mutation_befs", "cyopt_ga_cached", "r2_top_m", "surrogate_befs_r2_ens3"])
    args = parser.parse_args()

    if args.transition_workers < 1:
        raise ValueError("--transition-workers must be >= 1.")
    if args.max_total_cpu_cores < args.transition_workers:
        raise ValueError("--max-total-cpu-cores must be >= --transition-workers.")

    logical_gpu_ids = _configure_device_environment(
        args.gpu_ids,
        surrogate_cpu=bool(args.surrogate_cpu),
    )

    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    wait_for_ram_cushion(
        args.min_ram_free_gb,
        hard_abort_gb=args.hard_abort_ram_gb,
        label=f"eval_befs {args.objective} start",
    )

    from mdp.cy_rollout import load_cy_sample_rows
    rows = load_cy_sample_rows(args.samples_file, max_rows=args.max_polytopes)
    if args.specs_json:
        specs = json.loads(Path(args.specs_json).read_text(encoding="utf-8"))
    else:
        ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (STUDY_DIR / "checkpoints" / args.objective / "r2")
        specs = build_default_specs(ckpt_dir)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_rollout_path = out_dir / "rollouts.jsonl"

    done_keys: set[tuple[str, int]] = set()
    done_start_keys: set[tuple[str, int, int]] = set()
    existing_rows: list[dict] = []
    if per_rollout_path.exists():
        for line in per_rollout_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_rows.append(rec)
                done_start_keys.add((rec["algorithm"], int(rec["polytope_index"]), int(rec["start_index"])))
        counts: dict[tuple[str, int], int] = {}
        for rec in existing_rows:
            k = (rec["algorithm"], int(rec["polytope_index"]))
            counts[k] = counts.get(k, 0) + 1
        needed_by_p = {int(r["polytope_index"]): min(len(r["frst_list"]), args.num_starts) for r in rows}
        for k, cnt in counts.items():
            if cnt >= needed_by_p.get(k[1], args.num_starts):
                done_keys.add(k)

    pending_task_specs: list[tuple[dict, dict, int | None]] = []
    poly_use_counts: dict[int, int] = {}
    for sp in specs:
        for r in rows:
            p_idx = int(r["polytope_index"])
            if args.per_start_tasks:
                n_s = min(len(r["frst_list"]), args.num_starts)
                for s_i in range(n_s):
                    if (sp["name"], p_idx, s_i) in done_start_keys:
                        continue
                    pending_task_specs.append((sp, r, s_i))
                    poly_use_counts[p_idx] = poly_use_counts.get(p_idx, 0) + 1
            else:
                if (sp["name"], p_idx) in done_keys:
                    continue
                pending_task_specs.append((sp, r, None))
                poly_use_counts[p_idx] = poly_use_counts.get(p_idx, 0) + 1

    ctx = mp.get_context("spawn")
    precomputed_by_poly: dict[int, dict] = {}
    prebuilt_col_by_poly: dict[int, dict] = {}
    pending_polys = [r for r in rows if poly_use_counts.get(int(r["polytope_index"]), 0) >= 1]
    if pending_polys and not args.no_precompute_encodings:
        pre_workers = max(1, min(args.max_total_cpu_cores, max(8, len(pending_polys) * 16)))
        t_pre = time.perf_counter()
        print(
            f"[EVAL {args.objective}] Precomputing CyoptEncoding across 2-faces for {len(pending_polys)} polytopes "
            f"(workers={pre_workers})...",
            flush=True,
        )
        precomputed_by_poly, prebuilt_col_by_poly = _precompute_all_codebooks(
            pending_polys,
            num_starts=args.num_starts,
            seed=args.seed,
            max_workers=pre_workers,
            mp_context=ctx,
            compute_encodings=True,
        )
        print(
            f"[EVAL {args.objective}] Precomputed {len(precomputed_by_poly)} codebooks in "
            f"{time.perf_counter() - t_pre:.1f}s.",
            flush=True,
        )

    cpu_payloads, gpu_payloads = [], []
    for sp, r, target_s in pending_task_specs:
        p_idx = int(r["polytope_index"])
        item = (
            args.objective, r, args.num_starts, args.budget, args.seed, sp, target_s,
            args.transition_workers, precomputed_by_poly.get(p_idx), prebuilt_col_by_poly.get(p_idx),
            args.transition_pool_mem_gb, args.min_ram_free_gb, args.hard_abort_ram_gb,
        )
        if sp["kind"] == "surrogate" and not args.surrogate_cpu:
            gpu_payloads.append(item)
        else:
            cpu_payloads.append(item)

    max_rollout_slots = max(1, args.max_total_cpu_cores // args.transition_workers)
    n_gpu_w = 0
    n_cpu_w = 0
    serialize_cpu_after_gpu = False
    if gpu_payloads:
        raw_gpu_slots = len(logical_gpu_ids) * args.gpu_workers_per_gpu
        n_gpu_w = min(raw_gpu_slots, len(gpu_payloads), max_rollout_slots)
    if cpu_payloads:
        if gpu_payloads and max_rollout_slots == 1:
            # With only 1 rollout slot budget, run GPU and CPU pools sequentially to honor max_total_cpu_cores.
            n_gpu_w = 1
            n_cpu_w = 1
            serialize_cpu_after_gpu = True
        else:
            rem_slots = max(1, max_rollout_slots - n_gpu_w) if gpu_payloads else max_rollout_slots
            if gpu_payloads and n_gpu_w + rem_slots > max_rollout_slots:
                n_gpu_w = max(1, max_rollout_slots - 1)
                rem_slots = max(1, max_rollout_slots - n_gpu_w)
            n_cpu_w = min(args.cpu_workers, len(cpu_payloads), rem_slots)

    peak_rollout_slots = max(n_gpu_w, n_cpu_w) if serialize_cpu_after_gpu else (n_cpu_w + n_gpu_w)
    print(
        f"[EVAL {args.objective}] total_polys={len(rows)} algos={len(specs)} "
        f"pending_cpu={len(cpu_payloads)} pending_gpu={len(gpu_payloads)} "
        f"cpu_rollout_workers={n_cpu_w} gpu_rollout_workers={n_gpu_w} "
        f"transition_workers={args.transition_workers} "
        f"peak_geometry_cores={peak_rollout_slots * args.transition_workers}/{args.max_total_cpu_cores}",
        flush=True,
    )

    new_rows: list[dict] = []
    t0 = time.perf_counter()

    with per_rollout_path.open("a", encoding="utf-8") as handle:
        total_tasks = len(cpu_payloads) + len(gpu_payloads)
        done_cnt = 0
        failures: list[Exception] = []
        mtpc = args.max_tasks_per_child if args.max_tasks_per_child > 0 else None

        def _drain_futures(futs: list) -> None:
            nonlocal done_cnt
            for fut in as_completed(futs):
                try:
                    res_list = fut.result()
                except Exception as exc:
                    failures.append(exc)
                    print(f"[EVAL {args.objective}] TASK FAILED ({type(exc).__name__}): {exc}", flush=True)
                    continue
                for rec in res_list:
                    handle.write(json.dumps(rec) + "\n")
                    new_rows.append(rec)
                handle.flush()
                done_cnt += 1
                if done_cnt == 1 or done_cnt % 5 == 0 or done_cnt == total_tasks:
                    print(f"[EVAL {args.objective}] {done_cnt}/{total_tasks} tasks done ({time.perf_counter()-t0:.1f}s)", flush=True)

        cpu_pool = gpu_pool = None
        scorer_server: _MultiGpuScorerServer | None = None
        slot_tmpdir: tempfile.TemporaryDirectory | None = None
        try:
            if cpu_payloads and not serialize_cpu_after_gpu:
                cpu_pool = ProcessPoolExecutor(
                    max_workers=n_cpu_w,
                    mp_context=ctx,
                    initializer=_init_cpu_worker,
                    initargs=(args.transition_workers, args.transition_pool_mem_gb),
                    max_tasks_per_child=mtpc,
                )
            if gpu_payloads:
                init_cfgs = {
                    p_idx: col_d["configuration"]
                    for p_idx, col_d in prebuilt_col_by_poly.items()
                }
                scorer_server = _MultiGpuScorerServer(logical_gpu_ids, initial_configs=init_cfgs)
                slot_tmpdir = tempfile.TemporaryDirectory(prefix="cyjump_gpuslots_")
                slots = [gid for _ in range(args.gpu_workers_per_gpu) for gid in logical_gpu_ids]
                active_gids = slots[:n_gpu_w]
                gpu_slot_locks = []
                for slot_idx, gid in enumerate(active_gids):
                    lock_file = Path(slot_tmpdir.name) / f"slot_{slot_idx:03d}_gpu_{gid}.lock"
                    lock_file.touch()
                    gpu_slot_locks.append((str(lock_file), int(gid)))
                gpu_pool = ProcessPoolExecutor(
                    max_workers=n_gpu_w,
                    mp_context=ctx,
                    initializer=_init_gpu_worker,
                    initargs=(
                        tuple(gpu_slot_locks),
                        (scorer_server.address, scorer_server.authkey),
                        args.transition_workers,
                        args.transition_pool_mem_gb,
                    ),
                    max_tasks_per_child=mtpc,
                )
                ckpt_tuples = [
                    ((sp["checkpoint"],) if "checkpoint" in sp else tuple(sp["checkpoints"]))
                    for sp in specs
                    if sp["kind"] == "surrogate"
                ]
                if mtpc is None:
                    # Overlap coordinator Torch + GPU checkpoint loading with persistent worker pool startup.
                    warmup_futs = [gpu_pool.submit(_warmup_rollout_worker, i) for i in range(n_gpu_w)]
                    scorer_server.preload(ckpt_tuples, active_gids)
                    for wf in warmup_futs:
                        wf.result()
                else:
                    scorer_server.preload(ckpt_tuples, active_gids)

            active_futures = []
            if cpu_pool is not None:
                for p in cpu_payloads:
                    active_futures.append(cpu_pool.submit(_run_poly_algo, p))
            if gpu_pool is not None:
                for p in gpu_payloads:
                    active_futures.append(gpu_pool.submit(_run_poly_algo, p))
            if active_futures:
                _drain_futures(active_futures)

            if serialize_cpu_after_gpu and cpu_payloads:
                if gpu_pool is not None:
                    gpu_pool.shutdown(wait=True, cancel_futures=True)
                    gpu_pool = None
                cpu_pool = ProcessPoolExecutor(
                    max_workers=n_cpu_w,
                    mp_context=ctx,
                    initializer=_init_cpu_worker,
                    initargs=(args.transition_workers, args.transition_pool_mem_gb),
                    max_tasks_per_child=mtpc,
                )
                _drain_futures([cpu_pool.submit(_run_poly_algo, p) for p in cpu_payloads])

            if failures:
                raise RuntimeError(f"{len(failures)}/{total_tasks} tasks failed; first error: {failures[0]}") from failures[0]
        finally:
            if cpu_pool is not None:
                cpu_pool.shutdown(wait=True, cancel_futures=True)
            if gpu_pool is not None:
                gpu_pool.shutdown(wait=True, cancel_futures=True)
            if scorer_server is not None:
                scorer_server.close()
            if slot_tmpdir is not None:
                try:
                    slot_tmpdir.cleanup()
                except Exception:
                    pass

    all_rows = existing_rows + new_rows
    summary = summarize_benchmark(args.objective, all_rows, specs, args.budget, args.baselines)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    b_ref = "face_mutation_befs" if "face_mutation_befs" in summary["methods"] else None
    print(f"\n[{args.objective}] Benchmark ({summary['n_starts']} starts / {summary['n_polytopes']} polys, B={args.budget}):", flush=True)
    print(f"| Algorithm | best_raw ({summary['raw_label']}) | @100 | @250 | @500 | vs {b_ref or 'ref'} (Δu 95% CI, start W/T/L) | UniqFaces | Wall/GPU s |", flush=True)
    print("|---|---:|---:|---:|---:|---|---:|---:|", flush=True)
    for sp in specs:
        name = sp["name"]
        m = summary["methods"].get(name)
        if m is None:
            continue
        br = m["best_raw"]["mean"]
        c100 = m["curve_raw"].get("100", {}).get("mean", float("nan"))
        c250 = m["curve_raw"].get("250", {}).get("mean", float("nan"))
        c500 = m["curve_raw"].get("500", {}).get("mean", float("nan"))
        vs = m["vs"].get(b_ref) if b_ref else None
        vs_s = (
            f"{vs['utility_diff']['mean']:+.3f} [{vs['utility_diff']['ci_low']:+.3f},{vs['utility_diff']['ci_high']:+.3f}] "
            f"({vs['start_wtl'][0]}/{vs['start_wtl'][1]}/{vs['start_wtl'][2]})"
            if vs else "—"
        )
        uf = f"{m['mean_unique_faces_per_gen']:.2f}" if m["mean_unique_faces_per_gen"] is not None else "—"
        print(f"| {name} | {br:.3f} | {c100:.2f} | {c250:.2f} | {c500:.2f} | {vs_s} | {uf} | {m['mean_wall_sec']:.1f}/{m['mean_score_sec']:.1f} |", flush=True)


if __name__ == "__main__":
    main()

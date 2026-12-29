"""Phase 2: Live Search Evaluation Engine for any CY objective (held-out in-scale & zero-shot OOD)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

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


def _init_gpu_worker(gpu_queue) -> None:
    global _WORKER_GPU
    _WORKER_GPU = int(gpu_queue.get())
    gpu_queue.put(_WORKER_GPU)
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)


def _init_cpu_worker() -> None:
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)


def _get_scorer(ckpts: tuple[str, ...], device_str: str):
    key = (*ckpts, device_str)
    scorer = _WORKER_SCORERS.get(key)
    if scorer is None:
        from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer
        scorer = SurrogateEnsembleScorer(list(ckpts), device=device_str)
        _WORKER_SCORERS[key] = scorer
    return scorer


def _compute_symdiff(dna_a: tuple[int, ...] | list[int], dna_b: tuple[int, ...] | list[int],
                     codebook_canon: list[tuple]) -> int:
    sd = 0
    for pos, (a, b) in enumerate(zip(dna_a, dna_b)):
        if a != b:
            sd += len(set(codebook_canon[pos][a]) ^ set(codebook_canon[pos][b]))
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


def _run_poly_algo(payload: tuple) -> list[dict]:
    objective_name, row, num_starts, budget, seed, spec, target_start = payload
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from eval.algorithm import get_algorithm
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import CyoptGACachedAlgorithm, SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool

    algo_name = spec["name"]
    kind = spec["kind"]
    p_idx = int(row["polytope_index"])
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"eval {objective_name} {algo_name} p={p_idx}")
    row_trim = {**row, "frst_list": row["frst_list"][:num_starts]}

    reward, objective_fn, obj_spec = make_reward_and_objective(objective_name)
    goal = obj_spec["goal"]
    to_u = obj_spec["raw_to_utility"]

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            [row_trim], include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:num_starts]
        engine = CYRandomRolloutEngine(
            collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            reward_function=reward, state_cache_mode="lru", max_hot_states=2000, transition_pool=pool,
        )

        encoding = CyoptEncoding(
            starts, seed=derive_seed(seed, "cyopt_encoding", p_idx), max_points=12, samples=1000,
        )
        cb = encoding.metadata["face_triangulations"]
        codebook_canon = [
            tuple(tuple(tuple(tuple(int(v) for v in t) for t in entry) for entry in entries))
            for entries in cb if len(entries) > 1
        ]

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
                        symdiffs_eval.append(_compute_symdiff(pdna, dna, codebook_canon))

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
        gc.collect()
        return results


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
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gpu-workers-per-gpu", type=int, default=3)
    parser.add_argument("--max-tasks-per-child", type=int, default=2)
    parser.add_argument("--per-start-tasks", action="store_true")
    parser.add_argument("--surrogate-cpu", action="store_true")
    parser.add_argument("--baselines", nargs="+", default=["face_mutation_befs", "cyopt_ga_cached", "r2_top_m", "surrogate_befs_r2_ens3"])
    args = parser.parse_args()

    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"eval_befs {args.objective} start")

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

    cpu_payloads, gpu_payloads = [], []
    for sp in specs:
        for r in rows:
            p_idx = int(r["polytope_index"])
            if args.per_start_tasks:
                n_s = min(len(r["frst_list"]), args.num_starts)
                for s_i in range(n_s):
                    if (sp["name"], p_idx, s_i) in done_start_keys:
                        continue
                    item = (args.objective, r, args.num_starts, args.budget, args.seed, sp, s_i)
                    if sp["kind"] == "surrogate" and not args.surrogate_cpu:
                        gpu_payloads.append(item)
                    else:
                        cpu_payloads.append(item)
            else:
                if (sp["name"], p_idx) in done_keys:
                    continue
                item = (args.objective, r, args.num_starts, args.budget, args.seed, sp, None)
                if sp["kind"] == "surrogate" and not args.surrogate_cpu:
                    gpu_payloads.append(item)
                else:
                    cpu_payloads.append(item)

    print(
        f"[EVAL {args.objective}] total_polys={len(rows)} algos={len(specs)} "
        f"pending_cpu={len(cpu_payloads)} pending_gpu={len(gpu_payloads)}",
        flush=True,
    )

    new_rows: list[dict] = []
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()

    with per_rollout_path.open("a", encoding="utf-8") as handle:
        futures = []
        cpu_pool = gpu_pool = None
        mtpc = args.max_tasks_per_child if args.max_tasks_per_child > 0 else None
        try:
            if cpu_payloads:
                cpu_pool = ProcessPoolExecutor(
                    max_workers=min(args.cpu_workers, len(cpu_payloads)),
                    mp_context=ctx, initializer=_init_cpu_worker, max_tasks_per_child=mtpc,
                )
                for p in cpu_payloads:
                    futures.append(cpu_pool.submit(_run_poly_algo, p))
            if gpu_payloads:
                mgr = ctx.Manager()
                gpu_q = mgr.Queue()
                slots = [gid for _ in range(args.gpu_workers_per_gpu) for gid in args.gpu_ids]
                n_gpu_w = min(len(slots), len(gpu_payloads))
                for gid in slots[:n_gpu_w]:
                    gpu_q.put(gid)
                gpu_pool = ProcessPoolExecutor(
                    max_workers=n_gpu_w, mp_context=ctx,
                    initializer=_init_gpu_worker, initargs=(gpu_q,), max_tasks_per_child=mtpc,
                )
                for p in gpu_payloads:
                    futures.append(gpu_pool.submit(_run_poly_algo, p))

            done_cnt = 0
            failures = []
            for fut in as_completed(futures):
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
                if done_cnt == 1 or done_cnt % 5 == 0 or done_cnt == len(futures):
                    print(f"[EVAL {args.objective}] {done_cnt}/{len(futures)} tasks done ({time.perf_counter()-t0:.1f}s)", flush=True)
            if failures:
                raise RuntimeError(f"{len(failures)}/{len(futures)} tasks failed; first error: {failures[0]}") from failures[0]
        finally:
            if cpu_pool is not None:
                cpu_pool.shutdown(wait=True, cancel_futures=True)
            if gpu_pool is not None:
                gpu_pool.shutdown(wait=True, cancel_futures=True)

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

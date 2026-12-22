"""Phase 3 & 4 Live Search Evaluation Engine (dev sweep + strict h11=35 / h11=30 benchmarks).

Mirrors eval/pipeline.py budget accounting, CyoptEncoding construction, and rollout seeding exactly
while supporting parallel execution across Socket 1 CPUs (22-43,66-87) and GPUs 4-6.
"""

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

from common import STUDY_DIR, check_ram_cushion, wait_for_ram_cushion  # noqa: E402
from eval.config import derive_seed  # noqa: E402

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


def _run_poly_algo(payload: tuple) -> list[dict]:
    if len(payload) == 6:
        row, num_starts, budget, seed, spec, target_start = payload
    else:
        row, num_starts, budget, seed, spec = payload
        target_start = None
    from eval.algorithm import get_algorithm
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import CyoptGACachedAlgorithm, SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool
    from reward_functions import get_objective, get_reward

    algo_name = spec["name"]
    kind = spec["kind"]
    p_idx = int(row["polytope_index"])
    wait_for_ram_cushion(40.0, hard_abort_gb=32.0, label=f"eval {algo_name} p={p_idx}")
    row_trim = {**row, "frst_list": row["frst_list"][:num_starts]}

    reward = get_reward("max_kcup")
    objective = get_objective("max_kcup", reward=reward)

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

        encoding = None
        codebook_canon = None
        if kind != "best_first":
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
            if spec.get("local_flip_score"):
                from eval.sweep.icml_revision_20261220.scripts.local_flip import LocalFlipScore
                scorer = LocalFlipScore()
            else:
                scorer = _get_scorer(tuple(spec["checkpoints"]), device_str)

        results = []
        for s_idx, st in enumerate(starts):
            if target_start is not None and s_idx != int(target_start):
                continue
            r_seed = derive_seed(spec.get("search_seed", seed), "rollout",
                                 spec.get("rollout_seed_name", algo_name), p_idx, s_idx)
            if kind == "best_first":
                algo = get_algorithm("best_first")
            elif kind == "cyopt_ga":
                algo = get_algorithm("cyopt_ga", ga_population_size=50, ga_mutation_rate=0.1,
                                     ga_elitism=1, ga_max_stalled_generations=20)
                algo.encoding = encoding
            elif kind == "cyopt_ga_cached":
                algo = CyoptGACachedAlgorithm(population_size=50, mutation_rate=0.1,
                                              elitism=1, max_stalled_generations=20)
                algo.encoding = encoding
            elif kind == "face_mutation_befs":
                algo = get_algorithm("face_mutation_befs", mutations_per_parent=spec.get("mutations_per_parent", 16))
                algo.encoding = encoding
            elif kind in ("random_pool", "exact_score"):
                algo = SurrogateFaceBeFS(
                    name=algo_name,
                    mutations_per_parent=spec.get("mutations_per_parent", 16),
                    pool_size=spec.get("pool_size", 128),
                    mode=kind,
                    selection_rule=spec.get("selection_rule", "top_m"),
                    face_cap=spec.get("face_cap", 1),
                    crossover_fraction=spec.get("crossover_fraction", 0.0),
                    encoding=encoding,
                )
            elif kind == "surrogate":
                algo = SurrogateFaceBeFS(
                    name=algo_name,
                    mutations_per_parent=spec.get("mutations_per_parent", 16),
                    pool_size=spec.get("pool_size", 128),
                    mode="surrogate",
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
                    feas_prefilter=spec.get("feas_prefilter", False),
                    scorer=scorer,
                    encoding=encoding,
                )
            else:
                raise ValueError(f"Unknown algorithm kind: {kind!r}")

            curve: dict[int, float] = {}
            eval_dnas_by_gen: dict[int, list[tuple[int, ...]]] = {}
            score_secs: list[float] = []
            symdiffs_eval: list[int] = []
            seen_dnas: list[tuple[int, ...]] = []
            init_lnV = None
            exact_expansions = []
            trace_path = None
            if spec.get("trace_dir"):
                trace_path = Path(spec["trace_dir"]) / algo_name / f"p{p_idx}_s{s_idx}.jsonl"
                trace_path.parent.mkdir(exist_ok=True, parents=True)
                trace_path.with_suffix(".partial").write_text("")

            def on_query(ev: dict) -> None:
                nonlocal init_lnV
                if ev.get("status") != "ok":
                    return
                if trace_path is not None:
                    with trace_path.with_suffix(".partial").open("a") as stream:
                        print(json.dumps(dict(
                            version=1, query=ev["query_index"], objective=ev["objective"],
                            state_sha256=hashlib.sha256(ev["state_key"].encode()).hexdigest(),
                            dna=ev.get("dna", encoding.initial_dna[st.key]),
                        )), file=stream)
                if ev.get("is_initial"):
                    init_lnV = float(math.log(ev["objective"]))
                    curve[0] = init_lnV
                    return
                q = int(ev["query_index"])  # 1..budget
                curve[q] = float(math.log(ev["best_objective"]))
                if spec.get("log_progress") and (q == 1 or q % 100 == 0):
                    print(f"[QUERY] p={p_idx} s={s_idx} q={q} t={time.perf_counter()-t0:.1f}", flush=True)
                if "dna" in ev:
                    dna = tuple(ev["dna"])
                    seen_dnas.append(dna)
                    g_i = ev.get("generation_index")
                    if g_i is not None and codebook_canon is not None:
                        eval_dnas_by_gen.setdefault(int(g_i), []).append(dna)

            def on_expansion(ev: dict) -> None:
                if kind == "exact_score" and ev["status"] == "ok":
                    exact_expansions.append(algo.exact_expansion(ev))
                if "score_sec" in ev:
                    score_secs.append(float(ev["score_sec"]))
                g_i = ev.get("generation_index")
                if g_i is not None and "parent_dna" in ev and codebook_canon is not None:
                    pdna = ev["parent_dna"]
                    for dna in eval_dnas_by_gen.get(int(g_i), ()):
                        symdiffs_eval.append(_compute_symdiff(pdna, dna, codebook_canon))

            t0 = time.perf_counter()
            res = run_rollout(
                st, algo, engine, objective_function=objective, objective_goal="max",
                batch_objective_function=(lambda states: engine.objective_values(states, "max_kcup")),
                objective_budget=budget, seed=r_seed, start_index=s_idx, objective_name="max_kcup",
                on_query=on_query, on_expansion=on_expansion,
            )
            wall_sec = time.perf_counter() - t0

            if kind != "best_first":
                assert res.budget_overshoot == 0, f"Budget overshoot on {algo_name} p={p_idx} s={s_idx}: {res.budget_overshoot}"
            if seen_dnas and kind != "cyopt_ga":
                assert len(seen_dnas) == len(set(seen_dnas)), f"Duplicate DNA evaluation in {algo_name} p={p_idx} s={s_idx}"

            if trace_path is not None:
                assert len(seen_dnas) == res.objective_queries == budget
                trace_path.with_suffix(".partial").replace(trace_path)

            # Forward-fill anytime curve at standard checkpoints
            dense_curve = {}
            last_v = float(math.log(res.initial_objective))
            for q in range(0, budget + 1):
                if q in curve:
                    last_v = curve[q]
                if q in CURVE_BUDGETS or q == budget:
                    dense_curve[str(q)] = last_v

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

            init_lv = float(math.log(res.initial_objective))
            best_lv = float(dense_curve[str(budget)]) if kind == "best_first" else float(math.log(res.best_objective))
            results.append({
                "algorithm": algo_name,
                "polytope_index": p_idx,
                "start_index": s_idx,
                "seed": r_seed,
                "objective_queries": int(res.objective_queries),
                "budget_overshoot": int(res.budget_overshoot),
                "termination_reason": res.termination_reason,
                "init_lnV": init_lv,
                "best_lnV": best_lv,
                "gain_lnV": best_lv - init_lv,
                "curve": dense_curve,
                "wall_sec": round(wall_sec, 3),
                "score_sec": round(float(sum(score_secs)), 3),
                "symdiff_p50": float(np.median(sd_arr)) if len(sd_arr) else None,
                "symdiff_p90": float(np.percentile(sd_arr, 90)) if len(sd_arr) else None,
                "mean_unique_faces_per_gen": round(mean_unique_faces, 3) if mean_unique_faces is not None else None,
            })
            if trace_path is not None:
                results[-1]["codebook_sha256"] = encoding.metadata["codebook_sha256"]
            if kind == "exact_score":
                results[-1]["expansions"] = exact_expansions
        gc.collect()
        return results


def summarize_benchmark(rows: list[dict], specs: list[dict], budget: int, baseline_names: list[str]) -> dict:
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

    # Key each start by (polytope_index, start_index)
    keyed: dict[str, dict[tuple[int, int], dict]] = {
        a: {(r["polytope_index"], r["start_index"]): r for r in lst}
        for a, lst in by_algo.items()
    }
    common_keys = sorted(set.intersection(*(set(m.keys()) for m in keyed.values())))
    pids = [k[0] for k in common_keys]

    summary = {"n_starts": len(common_keys), "n_polytopes": len(set(pids)), "budget": budget, "methods": {}}
    ck_points = sorted({q for q in CURVE_BUDGETS if q <= budget} | {budget})

    for sp in specs:
        name = sp["name"]
        if name not in keyed:
            continue
        recs = [keyed[name][k] for k in common_keys]
        best_vals = [r["best_lnV"] for r in recs]
        gain_vals = [r["gain_lnV"] for r in recs]
        curve_summary = {
            str(q): _cluster_boot_diff([r["curve"][str(q)] for r in recs], None, pids, seed=q)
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
            bvals = [r["best_lnV"] for r in brecs]
            diff_stat = _cluster_boot_diff(best_vals, bvals, pids, seed=17)
            wins = sum(1 for x, y in zip(best_vals, bvals) if x - y > 1e-6)
            ties = sum(1 for x, y in zip(best_vals, bvals) if abs(x - y) <= 1e-6)
            losses = len(best_vals) - wins - ties
            # Polytope-level W/T/L (mean best_lnV over starts of each polytope)
            pw, pt, pl = 0, 0, 0
            for p in sorted(set(pids)):
                mx = np.mean([x for x, q in zip(best_vals, pids) if q == p])
                my = np.mean([y for y, q in zip(bvals, pids) if q == p])
                if mx - my > 1e-6:
                    pw += 1
                elif abs(mx - my) <= 1e-6:
                    pt += 1
                else:
                    pl += 1
            vs_baselines[bname] = {
                **diff_stat,
                "start_wtl": [wins, ties, losses],
                "poly_wtl": [pw, pt, pl],
            }

        summary["methods"][name] = {
            "best_lnV": _cluster_boot_diff(best_vals, None, pids, seed=1),
            "gain_lnV": _cluster_boot_diff(gain_vals, None, pids, seed=2),
            "curve": curve_summary,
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
    parser.add_argument("--samples-file", required=True)
    parser.add_argument("--specs-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-polytopes", type=int, default=20)
    parser.add_argument("--num-starts", type=int, default=2)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu-workers", type=int, default=24)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--gpu-workers-per-gpu", type=int, default=2)
    parser.add_argument("--max-tasks-per-child", type=int, default=2)
    parser.add_argument("--per-start-tasks", action="store_true", help="Dispatch each (algo, poly, start_idx) independently.")
    parser.add_argument("--baselines", nargs="+", default=["face_mutation_befs", "face_mutation_befs_randomK", "cyopt_ga", "cyopt_ga_cached", "best_first"])
    args = parser.parse_args()

    check_ram_cushion(40.0, label="phase3_eval_befs start")
    from mdp.cy_rollout import load_cy_sample_rows
    rows = load_cy_sample_rows(args.samples_file, max_rows=args.max_polytopes)
    specs = json.loads(Path(args.specs_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_rollout_path = out_dir / "rollouts.jsonl"

    # Load any already-completed rollouts for safe resume
    done_keys: set[tuple[str, int]] = set()
    done_start_keys: set[tuple[str, int, int]] = set()
    existing_rows: list[dict] = []
    if per_rollout_path.exists():
        for line in per_rollout_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_rows.append(rec)
                done_start_keys.add((rec["algorithm"], int(rec["polytope_index"]), int(rec["start_index"])))
        # Mark (algo, poly_index) complete if all min(len(frst_list), num_starts) starts present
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
                    item = (r, args.num_starts, args.budget, args.seed, sp, s_i)
                    if sp["kind"] == "surrogate" and sp.get("device") != "cpu":
                        gpu_payloads.append(item)
                    else:
                        cpu_payloads.append(item)
            else:
                if (sp["name"], p_idx) in done_keys:
                    continue
                item = (r, args.num_starts, args.budget, args.seed, sp)
                if sp["kind"] == "surrogate" and sp.get("device") != "cpu":
                    gpu_payloads.append(item)
                else:
                    cpu_payloads.append(item)

    print(f"[EVAL START] total_polys={len(rows)} algos={len(specs)} "
          f"pending_cpu={len(cpu_payloads)} pending_gpu={len(gpu_payloads)}", flush=True)

    new_rows: list[dict] = []
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()

    with per_rollout_path.open("a", encoding="utf-8") as handle:
        futures = []
        cpu_pool = None
        gpu_pool = None
        mtpc = args.max_tasks_per_child if args.max_tasks_per_child and args.max_tasks_per_child > 0 else None
        try:
            if cpu_payloads:
                cpu_pool = ProcessPoolExecutor(
                    max_workers=min(args.cpu_workers, len(cpu_payloads)),
                    mp_context=ctx, initializer=_init_cpu_worker,
                    max_tasks_per_child=mtpc,
                )
                for p in cpu_payloads:
                    futures.append(cpu_pool.submit(_run_poly_algo, p))
            if gpu_payloads:
                mgr = ctx.Manager()
                gpu_q = mgr.Queue()
                slots = []
                for _ in range(args.gpu_workers_per_gpu):
                    for gid in args.gpu_ids:
                        slots.append(gid)
                n_gpu_w = min(len(slots), len(gpu_payloads))
                for gid in slots[:n_gpu_w]:
                    gpu_q.put(gid)
                gpu_pool = ProcessPoolExecutor(
                    max_workers=n_gpu_w, mp_context=ctx,
                    initializer=_init_gpu_worker, initargs=(gpu_q,),
                    max_tasks_per_child=mtpc,
                )
                for p in gpu_payloads:
                    futures.append(gpu_pool.submit(_run_poly_algo, p))

            done_cnt = 0
            for fut in as_completed(futures):
                res_list = fut.result()
                for rec in res_list:
                    handle.write(json.dumps(rec) + "\n")
                    new_rows.append(rec)
                handle.flush()
                done_cnt += 1
                if done_cnt == 1 or done_cnt % 5 == 0 or done_cnt == len(futures):
                    print(f"[EVAL] {done_cnt}/{len(futures)} tasks done ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception:
            import traceback
            traceback.print_exc()
            raise
        finally:
            if cpu_pool is not None:
                cpu_pool.shutdown(wait=True, cancel_futures=True)
            if gpu_pool is not None:
                gpu_pool.shutdown(wait=True, cancel_futures=True)

    all_rows = existing_rows + new_rows
    summary = summarize_benchmark(all_rows, specs, args.budget, args.baselines)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    b_ref = next((b for b in args.baselines if b in summary["methods"]), None)
    print(f"\nBenchmark ({summary['n_starts']} paired starts / {summary['n_polytopes']} polys, budget={args.budget}):", flush=True)
    print(f"| Algorithm | best_lnV | @100 | @250 | @500 | vs {b_ref or 'ref'} (95% CI, start W/T/L) | Symdiff P90 | Wall/Score s |", flush=True)
    print("|---|---:|---:|---:|---:|---|---:|---:|", flush=True)
    for sp in specs:
        name = sp["name"]
        m = summary["methods"].get(name)
        if m is None:
            continue
        bl = m["best_lnV"]["mean"]
        c100 = m["curve"].get("100", {}).get("mean", float("nan"))
        c250 = m["curve"].get("250", {}).get("mean", float("nan"))
        c500 = m["curve"].get("500", {}).get("mean", float("nan"))
        vs = m["vs"].get(b_ref) if b_ref else None
        vs_s = (f"{vs['mean']:+.3f} [{vs['ci_low']:+.3f},{vs['ci_high']:+.3f}] ({vs['start_wtl'][0]}/{vs['start_wtl'][1]}/{vs['start_wtl'][2]})"
                if vs else "—")
        sd90 = f"{m['symdiff_p90']:.1f}" if m["symdiff_p90"] is not None else "—"
        print(f"| {name} | {bl:.3f} | {c100:.2f} | {c250:.2f} | {c500:.2f} | {vs_s} | {sd90} | {m['mean_wall_sec']:.1f}/{m['mean_score_sec']:.1f} |", flush=True)


if __name__ == "__main__":
    main()

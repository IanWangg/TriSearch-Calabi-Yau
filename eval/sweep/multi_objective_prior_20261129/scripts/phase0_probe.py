"""Phase 0 Diagnostics: timing, failure rate, tie rate, headroom, max_kcup correlation, and negative control."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.two_face_geometry_v2 import StateV2Builder, collate_v2_states  # noqa: E402
from eval.config import derive_seed  # noqa: E402
from models.cy_state_surrogate import build_surrogate_from_config  # noqa: E402
from obj_common import (  # noqa: E402
    STUDY_DIR, dataset_path_for, make_reward_and_objective, wait_for_ram_cushion,
)

MAX_KCUP_CKPTS = [
    REPO_ROOT / "eval/sweep/zero_shot_prior_20261124/checkpoints/phase4/r2_v2_s0.pt",
    REPO_ROOT / "eval/sweep/zero_shot_prior_20261124/checkpoints/phase4/r2_v2_s1.pt",
    REPO_ROOT / "eval/sweep/zero_shot_prior_20261124/checkpoints/phase4/r2_v2_s2.pt",
]


def _init_worker() -> None:
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)


def _probe_one(payload: tuple) -> dict:
    objective_name, h11, row, budget, seed = payload
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.face_mutation import draw_mutations
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool
    from mdp.cy_state_record import two_face_restrictions
    from reward_functions import get_objective, get_reward

    p_idx = int(row["polytope_index"])
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"phase0 {objective_name} h11={h11} p={p_idx}")
    reward, obj_fn, spec = make_reward_and_objective(objective_name)
    kcup_reward = get_reward("max_kcup")
    kcup_obj = get_objective("max_kcup", reward=kcup_reward)
    goal = spec["goal"]
    sign = -1.0 if goal == "max" else 1.0
    row_trim = {**row, "frst_list": row["frst_list"][:1]}

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            [row_trim], include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:1]
        if not starts:
            return {"objective": objective_name, "h11": h11, "polytope_index": p_idx, "error": "no starts"}
        st = starts[0]
        engine = CYRandomRolloutEngine(
            collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            reward_function=reward, state_cache_mode="none", transition_pool=pool,
        )
        encoding = CyoptEncoding(
            starts, seed=derive_seed(seed, "cyopt_encoding", p_idx), max_points=12, samples=1000,
        )
        start_dna = tuple(encoding.initial_dna[st.key])

        t0 = time.perf_counter()
        init_raw = float(obj_fn(st))
        init_dt = time.perf_counter() - t0
        init_u = spec["raw_to_utility"](init_raw)
        init_lnV = math.log(float(kcup_obj(st)))

        state_records = [{
            "dna": list(start_dna),
            "raw": init_raw,
            "utility": init_u,
            "lnV": init_lnV,
            "rest": two_face_restrictions(st.configuration, st.simplices),
        }]
        query_secs = [init_dt]
        n_attempted = 1
        n_failed = 0
        group_stats = []

        if encoding.bounds:
            frontier = [(sign * init_raw, 0, start_dna, init_u)]
            known = {start_dna}
            seq = queries = 0
            rng = np.random.default_rng(derive_seed(seed, "phase0", objective_name, p_idx))

            while frontier and queries < budget:
                _, _, p_dna, _ = heapq.heappop(frontier)
                children, _, _ = draw_mutations(p_dna, encoding.bounds, known, 16, rng)
                if not children:
                    continue
                grp_u = []
                for cdna in children:
                    known.add(cdna)
                    cand = encoding.decode(cdna, st)
                    if cand is None:
                        continue
                    n_attempted += 1
                    tq0 = time.perf_counter()
                    try:
                        cand.bind_objective_provider(engine.objective_value)
                        val = float(obj_fn(cand))
                        if not math.isfinite(val):
                            raise ValueError(f"Non-finite value {val}")
                        dt = time.perf_counter() - tq0
                        u_val = spec["raw_to_utility"](val)
                        lnV_val = math.log(float(kcup_obj(cand)))
                    except Exception:
                        n_failed += 1
                        continue
                    query_secs.append(dt)
                    queries += 1
                    grp_u.append(u_val)
                    state_records.append({
                        "dna": list(cdna),
                        "raw": val,
                        "utility": u_val,
                        "lnV": lnV_val,
                        "rest": two_face_restrictions(cand.configuration, cand.simplices),
                    })
                    seq += 1
                    heapq.heappush(frontier, (sign * val, seq, cdna, u_val))
                    if queries >= budget:
                        break
                if len(grp_u) >= 2:
                    arr = np.asarray(grp_u, dtype=np.float64)
                    n_g = len(arr)
                    diffs = np.abs(arr[:, None] - arr[None, :])
                    tri_u = diffs[np.triu_indices(n_g, k=1)]
                    tie_frac = float((tri_u <= 1e-4).mean())
                    n_distinct = len(np.unique(np.round(arr, 6)))
                    group_stats.append({
                        "n": n_g,
                        "std": float(arr.std()),
                        "range": float(arr.max() - arr.min()),
                        "tie_frac": tie_frac,
                        "n_distinct": int(n_distinct),
                    })

        u_arr = np.array([r["utility"] for r in state_records], dtype=np.float64)
        v_arr = np.array([r["lnV"] for r in state_records], dtype=np.float64)
        rho_kcup = float(spearmanr(u_arr, v_arr).correlation) if (np.ptp(u_arr) > 0 and np.ptp(v_arr) > 0) else float("nan")
        best_idx = int(np.argmax(u_arr))
        return {
            "objective": objective_name,
            "h11": h11,
            "polytope_index": p_idx,
            "configuration": st.configuration,
            "states": state_records,
            "query_secs": query_secs,
            "n_attempted": n_attempted,
            "n_failed": n_failed,
            "rho_kcup": rho_kcup,
            "group_stats": group_stats,
            "init_raw": init_raw,
            "best_raw": state_records[best_idx]["raw"],
            "init_u": init_u,
            "best_u": float(u_arr[best_idx]),
            "gain_u": float(u_arr[best_idx] - init_u),
        }


def _cross_objective_probe(poly_results: list[dict], device: torch.device) -> dict:
    if not all(p.exists() for p in MAX_KCUP_CKPTS):
        return {}
    models = []
    for cp in MAX_KCUP_CKPTS:
        payload = torch.load(cp, map_location=device, weights_only=False)
        mdl = build_surrogate_from_config(payload["config"], device=device)
        mdl.load_state_dict(payload["model"])
        mdl.eval()
        models.append(mdl)

    builder = StateV2Builder(max_polytopes=32, max_face_entries=50_000)
    rhos_by_key: dict[tuple[str, int], list[float]] = {}
    with torch.no_grad():
        for res in poly_results:
            if "error" in res:
                continue
            states = res["states"]
            if len(states) < 6:
                continue
            cfg = res["configuration"]
            graphs = [builder.build_from_restrictions(cfg, s["rest"]) for s in states]
            batch = collate_v2_states(graphs).to(device)
            per_m = []
            for mdl in models:
                sc, _, _ = mdl(batch)
                s_np = sc.double().cpu().numpy()
                if s_np.std() > 1e-8:
                    s_np = (s_np - s_np.mean()) / s_np.std()
                per_m.append(s_np)
            ens_sc = np.mean(per_m, axis=0)
            u_arr = np.array([s["utility"] for s in states], dtype=np.float64)
            if np.ptp(ens_sc) > 0 and np.ptp(u_arr) > 0:
                rho = float(spearmanr(ens_sc, u_arr).correlation)
                rhos_by_key.setdefault((res["objective"], res["h11"]), []).append(rho)
    return {
        f"{obj}_h{h11}": float(np.nanmean(vals))
        for (obj, h11), vals in sorted(rhos_by_key.items()) if vals
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objectives", nargs="+", default=["max_lightest_axion_f", "min_mori_cap"])
    parser.add_argument("--h11-values", type=int, nargs="+", default=[15, 20, 25, 30, 35])
    parser.add_argument("--polys-per-h11", type=int, default=5)
    parser.add_argument("--budget", type=int, default=40)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label="phase0_probe start")
    from mdp.cy_rollout import load_cy_sample_rows

    payloads = []
    for h11 in args.h11_values:
        split = "train" if h11 == 35 else "dev"
        path = dataset_path_for(split, h11)
        rows = load_cy_sample_rows(str(path), max_rows=args.polys_per_h11)
        for obj in args.objectives:
            for r in rows:
                payloads.append((obj, h11, r, args.budget, args.seed))

    print(f"[PHASE 0] Launching {len(payloads)} probe tasks across {args.workers} Socket-0 workers...", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    raw_results = []
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(payloads)), mp_context=ctx,
        initializer=_init_worker, max_tasks_per_child=4,
    ) as pool:
        for i, res in enumerate(pool.map(_probe_one, payloads), 1):
            raw_results.append(res)
            if i % 10 == 0 or i == len(payloads):
                print(f"[PHASE 0] {i}/{len(payloads)} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    neg_ctrl = _cross_objective_probe(raw_results, device)

    summary = {"budget": args.budget, "polys_per_h11": args.polys_per_h11, "cells": {}, "neg_control_max_kcup_spearman": neg_ctrl}
    for obj in args.objectives:
        for h11 in args.h11_values:
            cell_rows = [r for r in raw_results if r["objective"] == obj and r["h11"] == h11 and "error" not in r]
            if not cell_rows:
                continue
            qsecs = np.array([t for r in cell_rows for t in r["query_secs"]], dtype=np.float64)
            attempted = sum(r["n_attempted"] for r in cell_rows)
            failed = sum(r["n_failed"] for r in cell_rows)
            rhos = [r["rho_kcup"] for r in cell_rows if math.isfinite(r["rho_kcup"])]
            gstats = [g for r in cell_rows for g in r["group_stats"]]
            stds = [g["std"] for g in gstats]
            ties = [g["tie_frac"] for g in gstats]
            n_ge2 = [1.0 if g["n_distinct"] >= 2 else 0.0 for g in gstats]

            summary["cells"][f"{obj}_h{h11}"] = {
                "objective": obj,
                "h11": h11,
                "n_polytopes": len(cell_rows),
                "n_queries": int(len(qsecs)),
                "query_sec_mean": float(qsecs.mean()),
                "query_sec_median": float(np.median(qsecs)),
                "query_sec_p95": float(np.percentile(qsecs, 95)),
                "failure_rate": float(failed / max(attempted, 1)),
                "rho_kcup_mean": float(np.mean(rhos)) if rhos else float("nan"),
                "rho_kcup_min": float(np.min(rhos)) if rhos else float("nan"),
                "rho_kcup_max": float(np.max(rhos)) if rhos else float("nan"),
                "group_std_mean": float(np.mean(stds)) if stds else float("nan"),
                "group_std_median": float(np.median(stds)) if stds else float("nan"),
                "group_tie_frac_mean": float(np.mean(ties)) if ties else float("nan"),
                "group_non_tie_frac_median": float(1.0 - np.median(ties)) if ties else float("nan"),
                "group_ge2_distinct_frac": float(np.mean(n_ge2)) if n_ge2 else float("nan"),
                "init_raw_mean": float(np.mean([r["init_raw"] for r in cell_rows])),
                "best_raw_mean": float(np.mean([r["best_raw"] for r in cell_rows])),
                "gain_u_mean": float(np.mean([r["gain_u"] for r in cell_rows])),
                "max_kcup_neg_ctrl_rho": neg_ctrl.get(f"{obj}_h{h11}", float("nan")),
            }

    out_dir = STUDY_DIR / "results" / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Phase 0 Multi-Objective Diagnostics Report",
        "",
        f"Budget per polytope: `{args.budget}` | Polytopes per `(objective, h11)`: `{args.polys_per_h11}`",
        "",
        "| Objective | $h^{1,1}$ | Mean / P95 Query (s) | Fail Rate | $\\rho(u, \\ln V_{\\text{kcup}})$ | Group `std(u)` (Med / Mean) | Non-Tie (Med) | Init $\\to$ Best Raw (Gain $u$) | `max_kcup` Prior $\\rho$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for obj in args.objectives:
        for h11 in args.h11_values:
            c = summary["cells"].get(f"{obj}_h{h11}")
            if not c:
                continue
            lines.append(
                f"| `{obj}` | {h11} | {c['query_sec_mean']:.3f} / {c['query_sec_p95']:.3f} | "
                f"{100*c['failure_rate']:.2f}% | {c['rho_kcup_mean']:+.3f} [{c['rho_kcup_min']:+.2f},{c['rho_kcup_max']:+.2f}] | "
                f"{c['group_std_median']:.3f} / {c['group_std_mean']:.3f} | {100*c['group_non_tie_frac_median']:.1f}% | "
                f"{c['init_raw_mean']:.2f} -> {c['best_raw_mean']:.2f} ({c['gain_u_mean']:+.2f}) | {c['max_kcup_neg_ctrl_rho']:+.3f} |"
            )
    report_path = STUDY_DIR / "PHASE0_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()

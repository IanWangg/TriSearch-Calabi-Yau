"""Phase 1 (R2): On-policy Round-2 Expert Iteration trajectory collector across train polytopes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.config import derive_seed  # noqa: E402
from obj_common import (  # noqa: E402
    STUDY_DIR, dataset_path_for, make_reward_and_objective, wait_for_ram_cushion,
)

_SCORER = None
_WORKER_GPU = None


def _init_gpu_worker(gpu_queue, ckpts: tuple[str, ...]) -> None:
    global _WORKER_GPU, _SCORER
    _WORKER_GPU = int(gpu_queue.get())
    gpu_queue.put(_WORKER_GPU)
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer
    _SCORER = SurrogateEnsembleScorer(list(ckpts), device=f"cuda:{_WORKER_GPU}")


def _collect_r2_one(payload: tuple) -> dict:
    objective_name, row, h11, cfg, budget, seed = payload
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool
    from mdp.cy_state_record import canonical_simplices, two_face_restrictions

    t0 = time.perf_counter()
    p_idx = int(row["polytope_index"])
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"collect_r2 {objective_name} h11={h11} p={p_idx}")
    row_trim = {**row, "frst_list": row["frst_list"][:1]}
    reward, objective_fn, spec = make_reward_and_objective(objective_name)
    goal = spec["goal"]

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            [row_trim], include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:1]
        if not starts:
            return {"polytope_index": p_idx, "error": "no starts"}
        st = starts[0]
        engine = CYRandomRolloutEngine(
            collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            reward_function=reward, state_cache_mode="lru", max_hot_states=10000, transition_pool=pool,
        )
        encoding = CyoptEncoding(
            starts, seed=derive_seed(seed, "cyopt_encoding", p_idx), max_points=12, samples=1000,
        )
        codebook = encoding.metadata["face_triangulations"]
        interesting = [f for f, entries in enumerate(codebook) if len(entries) > 1]
        face_labels = [tuple(sorted(int(v) for v in face.labels)) for face in encoding.polytope.faces(2)]
        canon_faces = canonical_simplices(st.configuration.two_face_labels)
        canon_idx = {lbl: i for i, lbl in enumerate(canon_faces)}
        pos_to_canon_face = [canon_idx[face_labels[f]] for f in interesting]
        cb_canon = [
            tuple(tuple(tuple(tuple(int(v) for v in t) for t in entry) for entry in entries))
            for entries in [codebook[f] for f in interesting]
        ]

        start_dna = tuple(encoding.initial_dna[st.key])
        algo = SurrogateFaceBeFS(
            name="r2_collector",
            mutations_per_parent=cfg.get("mutations_per_parent", 16),
            pool_size=cfg.get("pool_size", 128),
            mode="surrogate",
            selection_rule=cfg.get("selection_rule", "top_m_plus_rand"),
            ucb_beta=cfg.get("ucb_beta", 0.5),
            rand_safeguard=cfg.get("rand_safeguard", 2),
            softmax_temp=cfg.get("softmax_temp", 0.5),
            crossover_fraction=cfg.get("crossover_fraction", 0.0),
            feas_prefilter=cfg.get("feas_prefilter", False),
            scorer=_SCORER,
            encoding=encoding,
        )

        records = []
        eval_by_gen: dict[int, list[tuple[tuple[int, ...], float, float]]] = {}

        def on_expansion(ev: dict) -> None:
            g_i = ev.get("generation_index")
            if g_i is None:
                return
            g_i = int(g_i)
            pdna = tuple(int(x) for x in ev["parent_dna"])
            p_u = spec["raw_to_utility"](ev["parent_objective"])
            for cdna, raw_v, u_v in eval_by_gen.get(g_i, ()):
                diffs = [i for i, (a, b) in enumerate(zip(pdna, cdna)) if a != b]
                dpos = diffs[0] if len(diffs) == 1 else None
                cface = pos_to_canon_face[dpos] if dpos is not None else None
                sd = sum(len(set(cb_canon[i][a]) ^ set(cb_canon[i][b])) for i, (a, b) in enumerate(zip(pdna, cdna)) if a != b)
                records.append({
                    "polytope_index": p_idx, "h11": h11, "split": "train", "start_index": 0,
                    "generation_index": g_i, "parent_dna": list(pdna), "dna": list(cdna),
                    "dna_position": dpos, "canon_face": cface, "face_symdiff": sd,
                    "feasible": True, "raw_obj": raw_v, "utility": u_v, "delta_utility": u_v - p_u,
                })
            for rej in ev.get("rejected_candidates", []):
                cdna = tuple(int(x) for x in rej["dna"])
                diffs = [i for i, (a, b) in enumerate(zip(pdna, cdna)) if a != b]
                dpos = diffs[0] if len(diffs) == 1 else None
                cface = pos_to_canon_face[dpos] if dpos is not None else None
                sd = sum(len(set(cb_canon[i][a]) ^ set(cb_canon[i][b])) for i, (a, b) in enumerate(zip(pdna, cdna)) if a != b)
                records.append({
                    "polytope_index": p_idx, "h11": h11, "split": "train", "start_index": 0,
                    "generation_index": g_i, "parent_dna": list(pdna), "dna": list(cdna),
                    "dna_position": dpos, "canon_face": cface, "face_symdiff": sd,
                    "feasible": False, "raw_obj": None, "utility": None, "delta_utility": None,
                })

        def on_query(ev: dict) -> None:
            if ev.get("status") != "ok":
                return
            raw_v = float(ev["objective"])
            u_v = spec["raw_to_utility"](raw_v)
            if ev.get("is_initial"):
                records.append({
                    "polytope_index": p_idx, "h11": h11, "split": "train", "start_index": 0,
                    "generation_index": -1, "parent_dna": None, "dna": list(start_dna),
                    "dna_position": None, "canon_face": None, "face_symdiff": 0,
                    "feasible": True, "raw_obj": raw_v, "utility": u_v, "delta_utility": 0.0,
                })
                return
            g_i = int(ev["generation_index"])
            cdna = tuple(int(x) for x in ev["dna"])
            eval_by_gen.setdefault(g_i, []).append((cdna, raw_v, u_v))

        r_seed = derive_seed(seed, "rollout", "r2_expert", p_idx, 0)
        run_rollout(
            st, algo, engine, objective_function=objective_fn, objective_goal=goal,
            batch_objective_function=(lambda states: engine.objective_values(states, objective_name)),
            objective_budget=budget, seed=r_seed, start_index=0, objective_name=objective_name,
            on_query=on_query, on_expansion=on_expansion,
        )
        return {
            "polytope_index": p_idx, "h11": h11,
            "codebook": codebook, "interesting": interesting, "pos_to_canon_face": pos_to_canon_face,
            "base_restrictions": two_face_restrictions(st.configuration, st.simplices),
            "configuration": st.configuration,
            "records": records, "sec": round(time.perf_counter() - t0, 2),
        }


def main() -> None:
    import torch
    from core.cytools_config import configure_cytools
    from mdp.cy_rollout import load_cy_sample_rows

    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", required=True)
    parser.add_argument("--h11-values", type=int, nargs="+", default=[20, 25, 30])
    parser.add_argument("--ckpt-dir", required=False)
    parser.add_argument("--max-per-h11", type=int, default=50)
    parser.add_argument("--budget", type=int, default=250)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gpu-workers-per-gpu", type=int, default=3)
    parser.add_argument("--out-dir", required=False)
    args = parser.parse_args()

    configure_cytools(worker=True)
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"collect_r2 {args.objective} start")

    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (STUDY_DIR / "checkpoints" / args.objective / "r1")
    ckpts = tuple(str((ckpt_dir / f"r1_v2_s{s}.pt").resolve()) for s in (0, 1, 2))
    cfg = {
        "pool_size": 128,
        "mutations_per_parent": 16,
        "selection_rule": "top_m_plus_rand",
        "rand_safeguard": 2,
        "crossover_fraction": 0.0,
        "feas_prefilter": False,
    }
    out_dir = Path(args.out_dir) if args.out_dir else (STUDY_DIR / "data" / args.objective / "trajectories_r2")
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    mgr = ctx.Manager()
    gpu_q = mgr.Queue()
    for _ in range(args.gpu_workers_per_gpu):
        for gid in args.gpu_ids:
            gpu_q.put(gid)
    n_workers = len(args.gpu_ids) * args.gpu_workers_per_gpu

    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=ctx,
        initializer=_init_gpu_worker, initargs=(gpu_q, ckpts),
    ) as pool:
        for h11 in args.h11_values:
            out_jsonl = out_dir / f"train_h11_{h11}.jsonl"
            out_meta = out_dir / f"train_h11_{h11}_polytopes.pt"
            if out_jsonl.exists() and out_meta.exists() and out_jsonl.stat().st_size > 0 and out_meta.stat().st_size > 0:
                print(f"[SKIP EXISTING R2] {out_jsonl}", flush=True)
                continue
            rows = load_cy_sample_rows(str(dataset_path_for("train", h11)), max_rows=args.max_per_h11)
            payloads = [(args.objective, r, h11, cfg, args.budget, args.seed) for r in rows]
            poly_meta = {}
            t0 = time.perf_counter()
            total = 0
            with out_jsonl.open("w", encoding="utf-8") as handle:
                futs = [pool.submit(_collect_r2_one, p) for p in payloads]
                for i, fut in enumerate(as_completed(futs), 1):
                    res = fut.result()
                    if "error" in res:
                        continue
                    p_idx = res["polytope_index"]
                    poly_meta[p_idx] = {
                        "configuration": res["configuration"],
                        "codebook": res["codebook"],
                        "interesting": res["interesting"],
                        "pos_to_canon_face": res["pos_to_canon_face"],
                        "base_restrictions": res["base_restrictions"],
                    }
                    for rec in res["records"]:
                        handle.write(json.dumps(rec) + "\n")
                    total += len(res["records"])
                    if i % 10 == 0 or i == len(payloads):
                        print(f"[{args.objective} R2 h11={h11}] {i}/{len(payloads)} polys, recs={total}, "
                              f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            torch.save(poly_meta, out_meta)
            print(f"[SAVED R2] {out_jsonl} ({total} recs) & {out_meta}", flush=True)


if __name__ == "__main__":
    main()

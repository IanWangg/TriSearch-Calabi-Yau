"""Phase 1 (R1): Collect uniform face_mutation_befs trajectories across specified h11 scales."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import heapq
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.algorithm.face_mutation import draw_mutations  # noqa: E402
from eval.config import derive_seed  # noqa: E402
from obj_common import (  # noqa: E402
    STUDY_DIR, dataset_path_for, make_reward_and_objective, wait_for_ram_cushion,
)


def _init_worker() -> None:
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)


def _collect_one_polytope(payload: tuple) -> dict:
    objective_name, row, h11, split, budget, mutations, num_starts_to_run, seed = payload
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool
    from mdp.cy_state_record import canonical_simplices, two_face_restrictions

    t0 = time.perf_counter()
    p_idx = int(row["polytope_index"])
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"collect_r1 {objective_name} h11={h11} p={p_idx}")
    reward, objective_fn, spec = make_reward_and_objective(objective_name)
    goal = spec["goal"]
    sign = -1.0 if goal == "max" else 1.0

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            [row], include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        starts = [st for st in col.initial_states if st.point_config_index == p_idx][:num_starts_to_run]
        if not starts:
            return {"polytope_index": p_idx, "error": "no starts"}
        engine = CYRandomRolloutEngine(
            collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            reward_function=reward, state_cache_mode="none", transition_pool=pool,
        )

        encoding = CyoptEncoding(
            starts, seed=derive_seed(seed, "cyopt_encoding", p_idx),
            max_points=12, samples=1000,
        )
        codebook = encoding.metadata["face_triangulations"]
        interesting = [f for f, entries in enumerate(codebook) if len(entries) > 1]
        face_labels = [tuple(sorted(int(v) for v in face.labels)) for face in encoding.polytope.faces(2)]
        canon_faces = canonical_simplices(starts[0].configuration.two_face_labels)
        canon_idx = {lbl: i for i, lbl in enumerate(canon_faces)}
        pos_to_canon_face = [canon_idx[face_labels[f]] for f in interesting]

        eval_cache: dict[tuple[int, ...], tuple[bool, float | None, float | None]] = {}
        records = []

        for s_idx, st in enumerate(starts):
            start_dna = tuple(encoding.initial_dna[st.key])
            init_raw = float(objective_fn(st))
            init_u = spec["raw_to_utility"](init_raw)
            eval_cache[start_dna] = (True, init_raw, init_u)
            records.append({
                "polytope_index": p_idx, "h11": h11, "split": split, "start_index": s_idx,
                "generation_index": -1, "parent_dna": None, "dna": list(start_dna),
                "dna_position": None, "canon_face": None, "face_symdiff": 0,
                "feasible": True, "raw_obj": init_raw, "utility": init_u, "delta_utility": 0.0,
            })
            if not encoding.bounds:
                continue

            frontier = [(sign * init_raw, 0, start_dna, init_u)]
            known = {start_dna}
            seq = gen = queries = 0
            rng = np.random.default_rng(derive_seed(seed, "rollout", "face_mutation_befs", p_idx, s_idx))

            while frontier and queries < budget:
                _, _, p_dna, p_u = heapq.heappop(frontier)
                children, _, _ = draw_mutations(p_dna, encoding.bounds, known, mutations, rng)
                if not children:
                    continue
                for cdna in children:
                    known.add(cdna)
                    diff_pos = next(i for i, (a, b) in enumerate(zip(p_dna, cdna)) if a != b)
                    f_code = interesting[diff_pos]
                    old_tris = {tuple(sorted(t)) for t in codebook[f_code][p_dna[diff_pos]]}
                    new_tris = {tuple(sorted(t)) for t in codebook[f_code][cdna[diff_pos]]}
                    symdiff = len(old_tris ^ new_tris)

                    cached = eval_cache.get(cdna)
                    if cached is not None:
                        feas, c_raw, c_u = cached
                    else:
                        cand = encoding.decode(cdna, st)
                        if cand is None:
                            feas, c_raw, c_u = False, None, None
                        else:
                            try:
                                cand.bind_objective_provider(engine.objective_value)
                                val = float(objective_fn(cand))
                                if not math.isfinite(val):
                                    feas, c_raw, c_u = False, None, None
                                else:
                                    feas, c_raw, c_u = True, val, spec["raw_to_utility"](val)
                            except Exception:
                                feas, c_raw, c_u = False, None, None
                        eval_cache[cdna] = (feas, c_raw, c_u)

                    if not feas:
                        records.append({
                            "polytope_index": p_idx, "h11": h11, "split": split, "start_index": s_idx,
                            "generation_index": gen, "parent_dna": list(p_dna), "dna": list(cdna),
                            "dna_position": diff_pos, "canon_face": pos_to_canon_face[diff_pos],
                            "face_symdiff": symdiff, "feasible": False,
                            "raw_obj": None, "utility": None, "delta_utility": None,
                        })
                        continue

                    queries += 1
                    du = float(c_u - p_u)
                    records.append({
                        "polytope_index": p_idx, "h11": h11, "split": split, "start_index": s_idx,
                        "generation_index": gen, "parent_dna": list(p_dna), "dna": list(cdna),
                        "dna_position": diff_pos, "canon_face": pos_to_canon_face[diff_pos],
                        "face_symdiff": symdiff, "feasible": True,
                        "raw_obj": c_raw, "utility": c_u, "delta_utility": du,
                    })
                    seq += 1
                    heapq.heappush(frontier, (sign * c_raw, seq, cdna, c_u))
                    if queries >= budget:
                        break
                gen += 1

        return {
            "polytope_index": p_idx, "h11": h11, "split": split,
            "codebook": codebook, "interesting": interesting, "pos_to_canon_face": pos_to_canon_face,
            "base_restrictions": two_face_restrictions(starts[0].configuration, starts[0].simplices),
            "configuration": starts[0].configuration,
            "records": records, "sec": round(time.perf_counter() - t0, 2),
        }


def collect_split(
    objective: str, split: str, h11: int, samples_path: Path, traj_dir: Path,
    *, max_polytopes: int, budget: int, starts_per_poly: int, workers: int, seed: int,
) -> None:
    import torch
    from mdp.cy_rollout import load_cy_sample_rows

    traj_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = traj_dir / f"{split}_h11_{h11}.jsonl"
    out_meta = traj_dir / f"{split}_h11_{h11}_polytopes.pt"
    if out_jsonl.exists() and out_meta.exists() and out_jsonl.stat().st_size > 0 and out_meta.stat().st_size > 0:
        print(f"[SKIP EXISTING] {out_jsonl} & {out_meta}", flush=True)
        return
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"before collect_r1 {objective} {split} h11={h11}")
    rows = load_cy_sample_rows(str(samples_path), max_rows=max_polytopes)

    payloads = [(objective, r, h11, split, budget, 16, starts_per_poly, seed) for r in rows]
    poly_meta = {}
    t0 = time.perf_counter()
    total_recs = 0
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(payloads)), mp_context=ctx,
        initializer=_init_worker,
    ) as pool, out_jsonl.open("w", encoding="utf-8") as handle:
        futs = [pool.submit(_collect_one_polytope, p) for p in payloads]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if "error" in res:
                print(f"[WARN] poly {res['polytope_index']} skipped: {res['error']}", flush=True)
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
            total_recs += len(res["records"])
            if i % 10 == 0 or i == len(payloads):
                print(
                    f"[{objective} R1 {split} h11={h11}] {i}/{len(payloads)} polys, "
                    f"recs={total_recs}, elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    torch.save(poly_meta, out_meta)
    print(f"[SAVED] {out_jsonl} ({total_recs} recs) & {out_meta}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", required=True)
    parser.add_argument("--h11-values", type=int, nargs="+", default=[20, 25, 30])
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--train-polys", type=int, default=100)
    parser.add_argument("--dev-polys", type=int, default=20)
    parser.add_argument("--starts-per-poly", type=int, default=2)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--traj-dir", default=None)
    args = parser.parse_args()

    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    traj_dir = Path(args.traj_dir) if args.traj_dir else (STUDY_DIR / "data" / args.objective / "trajectories_r1")

    for split, max_p in (("train", args.train_polys), ("dev", args.dev_polys)):
        for h11 in args.h11_values:
            collect_split(
                args.objective, split, h11, dataset_path_for(split, h11), traj_dir,
                max_polytopes=max_p, budget=args.budget,
                starts_per_poly=args.starts_per_poly, workers=args.workers, seed=args.seed,
            )


if __name__ == "__main__":
    main()

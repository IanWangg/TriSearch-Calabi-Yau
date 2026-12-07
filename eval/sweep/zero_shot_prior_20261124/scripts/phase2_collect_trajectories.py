"""Collect uniform face_mutation_befs trajectories across h11={20,25,30} on Socket 1 CPUs."""

from __future__ import annotations

import argparse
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

from common import STUDY_DIR, wait_for_ram_cushion  # noqa: E402
from eval.config import derive_seed  # noqa: E402
from eval.algorithm.face_mutation import draw_mutations  # noqa: E402

TRAJ_DIR = STUDY_DIR / "data" / "trajectories_r1"


def _collect_one_polytope(payload: tuple) -> dict:
    row, h11, split, budget, mutations, num_starts_to_run, seed = payload
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool
    from mdp.cy_state_record import canonical_simplices, two_face_restrictions
    from reward_functions import get_objective, get_reward

    t0 = time.perf_counter()
    p_idx = int(row["polytope_index"])
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"collect p={p_idx}")
    reward = get_reward("max_kcup")
    objective = get_objective("max_kcup", reward=reward)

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

        eval_cache: dict[tuple[int, ...], tuple[bool, float | None]] = {}
        records = []

        for s_idx, st in enumerate(starts):
            start_dna = tuple(encoding.initial_dna[st.key])
            init_obj = float(objective(st))
            init_lnV = float(math.log(init_obj))
            eval_cache[start_dna] = (True, init_lnV)
            records.append({
                "polytope_index": p_idx, "h11": h11, "split": split, "start_index": s_idx,
                "generation_index": -1, "parent_dna": None, "dna": list(start_dna),
                "dna_position": None, "canon_face": None, "face_symdiff": 0,
                "feasible": True, "lnV": init_lnV, "dlnV": 0.0,
            })
            if not encoding.bounds:
                continue

            frontier = [(-init_obj, 0, start_dna, init_lnV)]
            known = {start_dna}
            seq = gen = queries = 0
            rng = np.random.default_rng(derive_seed(seed, "rollout", "face_mutation_befs", p_idx, s_idx))

            while frontier and queries < budget:
                _, _, p_dna, p_lnV = heapq.heappop(frontier)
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
                        feas, clnv = cached
                    else:
                        cand = encoding.decode(cdna, st)
                        if cand is None:
                            feas, clnv = False, None
                        else:
                            cand.bind_objective_provider(engine.objective_value)
                            val = float(objective(cand))
                            if not math.isfinite(val) or val <= 0:
                                feas, clnv = False, None
                            else:
                                feas, clnv = True, float(math.log(val))
                        eval_cache[cdna] = (feas, clnv)

                    if not feas:
                        records.append({
                            "polytope_index": p_idx, "h11": h11, "split": split, "start_index": s_idx,
                            "generation_index": gen, "parent_dna": list(p_dna), "dna": list(cdna),
                            "dna_position": diff_pos, "canon_face": pos_to_canon_face[diff_pos],
                            "face_symdiff": symdiff, "feasible": False, "lnV": None, "dlnV": None,
                        })
                        continue

                    queries += 1
                    dlnV = float(clnv - p_lnV)
                    records.append({
                        "polytope_index": p_idx, "h11": h11, "split": split, "start_index": s_idx,
                        "generation_index": gen, "parent_dna": list(p_dna), "dna": list(cdna),
                        "dna_position": diff_pos, "canon_face": pos_to_canon_face[diff_pos],
                        "face_symdiff": symdiff, "feasible": True, "lnV": clnv, "dlnV": dlnV,
                    })
                    seq += 1
                    heapq.heappush(frontier, (-clnv, seq, cdna, clnv))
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


def collect_split(split: str, h11: int, samples_path: Path, *, max_polytopes: int,
                  budget: int, starts_per_poly: int, workers: int, seed: int) -> None:
    from mdp.cy_rollout import load_cy_sample_rows

    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = TRAJ_DIR / f"{split}_h11_{h11}.jsonl"
    out_meta = TRAJ_DIR / f"{split}_h11_{h11}_polytopes.pt"
    if out_jsonl.exists() and out_meta.exists() and out_jsonl.stat().st_size > 0 and out_meta.stat().st_size > 0:
        print(f"[SKIP EXISTING] {out_jsonl} & {out_meta}", flush=True)
        return
    wait_for_ram_cushion(36.0, hard_abort_gb=32.0, label=f"before collect {split} h11={h11}")
    rows = load_cy_sample_rows(str(samples_path), max_rows=max_polytopes)

    payloads = [(r, h11, split, budget, 16, starts_per_poly, seed) for r in rows]
    poly_meta = {}
    t0 = time.perf_counter()
    total_recs = 0
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool, out_jsonl.open("w", encoding="utf-8") as handle:
        for i, res in enumerate(pool.imap_unordered(_collect_one_polytope, payloads), 1):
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
                print(f"[{split} h11={h11}] {i}/{len(payloads)} polys done, recs={total_recs}, "
                      f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    import torch
    torch.save(poly_meta, out_meta)
    print(f"[SAVED] {out_jsonl} ({total_recs} recs) & {out_meta}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sources = [
        ("train", 20, REPO_ROOT / "data/cy/favorable_v1/train/h11_20.samples.jsonl", 100, 2),
        ("train", 25, REPO_ROOT / "data/cy/favorable_25_30_v1/train/h11_25.samples.jsonl", 100, 2),
        ("train", 30, REPO_ROOT / "data/cy/favorable_25_30_v1/train/h11_30.samples.jsonl", 100, 2),
        ("dev", 20, REPO_ROOT / "data/cy/favorable_v1/dev/h11_20.samples.jsonl", 20, 2),
        ("dev", 25, REPO_ROOT / "data/cy/favorable_25_30_v1/dev/h11_25.samples.jsonl", 20, 2),
        ("dev", 30, REPO_ROOT / "data/cy/favorable_25_30_v1/dev/h11_30.samples.jsonl", 20, 2),
    ]
    for split, h11, path, max_p, n_starts in sources:
        collect_split(
            split, h11, path, max_polytopes=max_p, budget=args.budget,
            starts_per_poly=n_starts, workers=args.workers, seed=args.seed,
        )


if __name__ == "__main__":
    main()

"""Phase 4: On-policy Round-2 Expert Iteration trajectory collector across 150 train polytopes."""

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

from common import STUDY_DIR, check_ram_cushion  # noqa: E402
from eval.config import derive_seed  # noqa: E402

_SCORER = None
_WORKER_GPU = None


def _init_gpu_worker(gpu_queue, ckpts: tuple[str, ...]) -> None:
    global _WORKER_GPU, _SCORER
    _WORKER_GPU = int(gpu_queue.get())
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer
    _SCORER = SurrogateEnsembleScorer(list(ckpts), device=f"cuda:{_WORKER_GPU}")


def _collect_r2_one(payload: tuple) -> dict:
    row, h11, cfg, budget, seed = payload
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool
    from mdp.cy_state_record import canonical_simplices, two_face_restrictions
    from reward_functions import get_objective, get_reward

    t0 = time.perf_counter()
    p_idx = int(row["polytope_index"])
    row_trim = {**row, "frst_list": row["frst_list"][:1]}
    reward = get_reward("max_kcup")
    objective = get_objective("max_kcup", reward=reward)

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
            selection_rule=cfg.get("selection_rule", "top_m"),
            ucb_beta=cfg.get("ucb_beta", 0.5),
            rand_safeguard=cfg.get("rand_safeguard", 2),
            softmax_temp=cfg.get("softmax_temp", 0.5),
            crossover_fraction=cfg.get("crossover_fraction", 0.0),
            feas_prefilter=cfg.get("feas_prefilter", False),
            scorer=_SCORER,
            encoding=encoding,
        )

        records = []
        eval_by_gen: dict[int, list[tuple[tuple[int, ...], float]]] = {}

        def on_expansion(ev: dict) -> None:
            g_i = ev.get("generation_index")
            if g_i is None:
                return
            g_i = int(g_i)
            pdna = tuple(int(x) for x in ev["parent_dna"])
            plnv = float(math.log(ev["parent_objective"]))
            for cdna, lnV in eval_by_gen.get(g_i, ()):
                diffs = [i for i, (a, b) in enumerate(zip(pdna, cdna)) if a != b]
                dpos = diffs[0] if len(diffs) == 1 else None
                cface = pos_to_canon_face[dpos] if dpos is not None else None
                sd = sum(len(set(cb_canon[i][a]) ^ set(cb_canon[i][b])) for i, (a, b) in enumerate(zip(pdna, cdna)) if a != b)
                records.append({
                    "polytope_index": p_idx, "h11": h11, "split": "train", "start_index": 0,
                    "generation_index": g_i, "parent_dna": list(pdna), "dna": list(cdna),
                    "dna_position": dpos, "canon_face": cface, "face_symdiff": sd,
                    "feasible": True, "lnV": lnV, "dlnV": lnV - plnv,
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
                    "feasible": False, "lnV": None, "dlnV": None,
                })

        def on_query(ev: dict) -> None:
            if ev.get("status") != "ok":
                return
            lnV = float(math.log(ev["objective"]))
            if ev.get("is_initial"):
                records.append({
                    "polytope_index": p_idx, "h11": h11, "split": "train", "start_index": 0,
                    "generation_index": -1, "parent_dna": None, "dna": list(start_dna),
                    "dna_position": None, "canon_face": None, "face_symdiff": 0,
                    "feasible": True, "lnV": lnV, "dlnV": 0.0,
                })
                return
            g_i = int(ev["generation_index"])
            cdna = tuple(int(x) for x in ev["dna"])
            eval_by_gen.setdefault(g_i, []).append((cdna, lnV))

        r_seed = derive_seed(seed, "rollout", "r2_expert", p_idx, 0)
        run_rollout(
            st, algo, engine, objective_function=objective, objective_goal="max",
            batch_objective_function=(lambda states: engine.objective_values(states, "max_kcup")),
            objective_budget=budget, seed=r_seed, start_index=0, objective_name="max_kcup",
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
    from mdp.cy_rollout import load_cy_sample_rows

    parser = argparse.ArgumentParser()
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--max-per-h11", type=int, default=50)
    parser.add_argument("--budget", type=int, default=250)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--gpu-workers-per-gpu", type=int, default=2)
    parser.add_argument("--out-dir", default=str(STUDY_DIR / "data" / "trajectories_r2"))
    args = parser.parse_args()

    check_ram_cushion(34.0, label="phase4 R2 trajectory collection start")
    cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    ckpts = tuple(cfg["checkpoints"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        (20, REPO_ROOT / "data/cy/favorable_v1/train/h11_20.samples.jsonl"),
        (25, REPO_ROOT / "data/cy/favorable_25_30_v1/train/h11_25.samples.jsonl"),
        (30, REPO_ROOT / "data/cy/favorable_25_30_v1/train/h11_30.samples.jsonl"),
    ]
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
        for h11, path in sources:
            rows = load_cy_sample_rows(str(path), max_rows=args.max_per_h11)
            payloads = [(r, h11, cfg, args.budget, args.seed) for r in rows]
            poly_meta = {}
            out_jsonl = out_dir / f"train_h11_{h11}.jsonl"
            out_meta = out_dir / f"train_h11_{h11}_polytopes.pt"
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
                        print(f"[R2 h11={h11}] {i}/{len(payloads)} polys, recs={total}, "
                              f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            torch.save(poly_meta, out_meta)
            print(f"[SAVED R2] {out_jsonl} ({total} recs) & {out_meta}", flush=True)


if __name__ == "__main__":
    main()

"""Collect empirical diagnostics for the three CYJump method components:
1. Macro-Jump BeFS vs Two-Face Elementary Flips vs Multi-Face Crossover:
   - Real intra-face shortest 2D flip-path valley on h11=30
   - Elementary flip step change vs single-face macro-jump step change
   - Global cone-regularity survival rate vs number of simultaneously mutated faces m in {1,2,3,5,8,L//2} across h11={30,35,50}
2. Value Regression vs Scale-Normalized Top-Heavy Ranking:
   - Cross-scale and inter-polytope vs within-pool ln(V_cup) distribution & variance decomposition
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau")
sys.path.insert(0, str(REPO_ROOT))

from eval.algorithm.cyopt_ga import CyoptEncoding  # noqa: E402
from eval.config import derive_seed  # noqa: E402
from mdp.cy_rollout import (  # noqa: E402
    CYRandomRolloutEngine,
    build_cy_rollout_collection,
    create_transition_pool,
    load_cy_sample_rows,
)
from reward_functions import get_objective, get_reward  # noqa: E402

STUDY_DIR = REPO_ROOT / "eval" / "sweep" / "zero_shot_prior_20261124"
OUT_JSON = STUDY_DIR / "results" / "review_ablations" / "method_diagnostics.json"


def find_intra_face_flip_valley() -> dict:
    """Find a concrete multi-flip intra-face path on test h11=30 exhibiting a volume valley."""
    rows = load_cy_sample_rows(str(REPO_ROOT / "data/cy/favorable_v1/test/h11_30.samples.jsonl"), max_rows=5)
    reward = get_reward("max_kcup")
    objective = get_objective("max_kcup", reward=reward)

    best_case = None
    elem_abs_dlnv = []
    jump_abs_dlnv = []
    elem_degrees = []

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            rows,
            include_points_interior_to_facets=False,
            neighbor_mode="two_neighbors",
            transition_pool=pool,
            include_two_face_metadata=True,
        )
        engine = CYRandomRolloutEngine(
            collection=col,
            include_points_interior_to_facets=False,
            neighbor_mode="two_neighbors",
            reward_function=reward,
            state_cache_mode="lru",
            max_hot_states=2000,
            transition_pool=pool,
        )

        for r_idx, row in enumerate(rows[:4]):
            p_idx = int(row["polytope_index"])
            starts = [s for s in col.initial_states if s.point_config_index == p_idx][:1]
            st0 = starts[0]
            v0 = math.log(float(objective(st0)))

            # Measure elementary 2-face flip degree & step dlnV on st0
            acts_by_s, _ = engine.candidate_actions_for_states([st0])
            acts = acts_by_s[0]
            elem_degrees.append(len(acts))
            transitions = engine.nodes_by_key[st0.key].transitions
            rng = np.random.default_rng(100 + r_idx)
            samp_acts = [acts[i] for i in rng.choice(len(acts), size=min(20, len(acts)), replace=False)]
            for a in samp_acts:
                cand = engine.materialize_transition(st0, transitions[a])
                va = math.log(float(objective(cand)))
                elem_abs_dlnv.append(float(va - v0))

            enc = CyoptEncoding(starts, seed=derive_seed(0, "cyopt_encoding", p_idx), max_points=12, samples=1000)
            cb = enc.metadata["face_triangulations"]
            interesting = [f for f, e in enumerate(cb) if len(e) > 1]
            pdna = tuple(enc.initial_dna[st0.key])

            # Sample 40 random single-face jumps to record jump dlnV distribution
            for _ in range(40):
                pos = int(rng.integers(len(enc.bounds)))
                lo, hi = enc.bounds[pos]
                val = int(rng.integers(lo, hi + 1))
                if val == pdna[pos]:
                    continue
                cdna = pdna[:pos] + (val,) + pdna[pos + 1 :]
                cand = enc.decode(cdna, st0)
                if cand is not None:
                    cand.bind_objective_provider(engine.objective_value)
                    vc = math.log(float(objective(cand)))
                    jump_abs_dlnv.append(float(vc - v0))

            # Search medium-to-large faces (7..12 pts) for a multi-flip path with a genuine valley
            for pos, f_idx in enumerate(interesting):
                entries = cb[f_idx]
                if not (12 <= len(entries) <= 400):
                    continue
                tris_sets = [frozenset(tuple(int(v) for v in t) for t in entry) for entry in entries]
                n_e = len(tris_sets)
                # Two 2D triangulations are connected by an elementary flip iff symmetric diff of triangles == 4
                adj = [[] for _ in range(n_e)]
                for i in range(n_e):
                    ti = tris_sets[i]
                    for j in range(i + 1, n_e):
                        if len(ti ^ tris_sets[j]) == 4:
                            adj[i].append(j)
                            adj[j].append(i)

                src = pdna[pos]
                dist = [-1] * n_e
                parent = [-1] * n_e
                dist[src] = 0
                q = deque([src])
                while q:
                    u = q.popleft()
                    for w in adj[u]:
                        if dist[w] == -1:
                            dist[w] = dist[u] + 1
                            parent[w] = u
                            q.append(w)

                # Check targets at flip distance >= 4
                far_nodes = [u for u in range(n_e) if dist[u] >= 4]
                if not far_nodes:
                    continue
                rng.shuffle(far_nodes)
                for tgt in far_nodes[:12]:
                    cdna = pdna[:pos] + (tgt,) + pdna[pos + 1 :]
                    cand_tgt = enc.decode(cdna, st0)
                    if cand_tgt is None:
                        continue
                    cand_tgt.bind_objective_provider(engine.objective_value)
                    vtgt = math.log(float(objective(cand_tgt)))
                    if vtgt - v0 < 0.8:
                        continue
                    # Reconstruct shortest 2D flip path src -> ... -> tgt
                    path_nodes = []
                    cur = tgt
                    while cur != -1:
                        path_nodes.append(cur)
                        cur = parent[cur]
                    path_nodes.reverse()

                    # Evaluate every intermediate state along this shortest 2D flip path
                    path_vals = [v0]
                    all_reg = True
                    for node_i in path_nodes[1:-1]:
                        mdna = pdna[:pos] + (node_i,) + pdna[pos + 1 :]
                        mcand = enc.decode(mdna, st0)
                        if mcand is None:
                            all_reg = False
                            path_vals.append(None)
                        else:
                            mcand.bind_objective_provider(engine.objective_value)
                            path_vals.append(math.log(float(objective(mcand))))
                    path_vals.append(vtgt)

                    finite_mid = [x for x in path_vals[1:-1] if x is not None]
                    valley_depth = (v0 - min(finite_mid)) if finite_mid else 0.0
                    score_case = (vtgt - v0) + 2.0 * max(0.0, valley_depth) + (0.5 if all_reg else 0.0) + 0.1 * len(path_nodes)
                    if all_reg and valley_depth > 0.15 and (best_case is None or score_case > best_case["score"]):
                        best_case = {
                            "score": score_case,
                            "polytope_index": p_idx,
                            "face_index": f_idx,
                            "face_num_points": enc.metadata["face_point_counts"][f_idx],
                            "num_codebook_entries": n_e,
                            "flip_distance": len(path_nodes) - 1,
                            "symdiff_triangles": len(tris_sets[src] ^ tris_sets[tgt]),
                            "path_lnV": path_vals,
                            "init_lnV": v0,
                            "target_lnV": vtgt,
                            "valley_depth": valley_depth,
                        }
                        print(f"[FOUND VALLEY] p={p_idx} f={f_idx} dist={len(path_nodes)-1} v0={v0:.3f} min_mid={min(finite_mid):.3f} vtgt={vtgt:.3f}")

    return {
        "valley_example": best_case,
        "elem_flip_degrees": elem_degrees,
        "elem_dlnV": elem_abs_dlnv,
        "macro_jump_dlnV": jump_abs_dlnv,
    }


def measure_multiface_regularity() -> dict:
    """Measure global cone-regularity rate vs number of simultaneously mutated faces m."""
    out = {}
    configs = [
        ("h30", "data/cy/favorable_v1/test/h11_30.samples.jsonl", 8),
        ("h35", "data/cy/favorable_large_v1/train/h11_35.samples.jsonl", 8),
        ("h50", "data/cy/favorable_large_v1/train/h11_50.samples.jsonl", 5),
    ]
    m_list = [1, 2, 3, 5, 8, -1]  # -1 denotes L // 2 (50% crossover)

    with create_transition_pool(num_workers=1) as pool:
        for tag, rel_path, n_polys in configs:
            rows = load_cy_sample_rows(str(REPO_ROOT / rel_path), max_rows=n_polys)
            col = build_cy_rollout_collection(
                rows,
                include_points_interior_to_facets=False,
                neighbor_mode="two_neighbors",
                transition_pool=pool,
                include_two_face_metadata=True,
            )
            rates_by_m = {str(m): [] for m in m_list}
            rng = np.random.default_rng(42)
            for row in rows:
                p_idx = int(row["polytope_index"])
                starts = [s for s in col.initial_states if s.point_config_index == p_idx][:1]
                st0 = starts[0]
                enc = CyoptEncoding(starts, seed=derive_seed(0, "cyopt_encoding", p_idx), max_points=12, samples=1000)
                pdna = list(enc.initial_dna[st0.key])
                L = len(enc.bounds)
                if L < 4:
                    continue
                for m in m_list:
                    k_mut = max(1, L // 2) if m == -1 else min(m, L)
                    ok = 0
                    n_trials = 40
                    for _ in range(n_trials):
                        cdna = list(pdna)
                        positions = rng.choice(L, size=k_mut, replace=False)
                        for pos in positions:
                            lo, hi = enc.bounds[int(pos)]
                            entry = int(rng.integers(lo, hi))
                            cdna[int(pos)] = entry + int(entry >= pdna[int(pos)])
                        if enc.decode(tuple(cdna), st0) is not None:
                            ok += 1
                    rates_by_m[str(m)].append(ok / n_trials)
            out[tag] = {k: float(np.mean(v)) for k, v in rates_by_m.items() if v}
            print(f"[REGULARITY {tag}] {out[tag]}")
    return out


def measure_lnv_scale_and_variance() -> dict:
    """Measure ln(V_cup) scale shift and between-polytope vs within-pool variance."""
    cache_dir = STUDY_DIR / "cache" / "r2_states"
    scale_stats = {}
    for h11 in (20, 25, 30):
        payload = torch.load(cache_dir / f"train_h11_{h11}.pt", map_location="cpu", weights_only=False)
        all_vals = []
        poly_means = []
        within_stds = []
        dlnv_all = []
        for p, c in payload["poly_data"].items():
            v = np.asarray(c["pool_lnV"], dtype=np.float64)
            v = v[np.isfinite(v)]
            if len(v) >= 2:
                all_vals.extend(v.tolist())
                poly_means.append(float(v.mean()))
            for g in c["groups"]:
                feas = g["feasible"]
                dv = g["dlnV"][feas]
                lv = g["lnV"][feas]
                if len(lv) >= 4:
                    within_stds.append(float(np.std(lv)))
                    dlnv_all.extend(dv[np.isfinite(dv)].tolist())
        arr = np.asarray(all_vals)
        tot_var = float(np.var(arr))
        between_var = float(np.var(poly_means))
        scale_stats[f"h{h11}"] = {
            "mean": float(arr.mean()),
            "p10": float(np.percentile(arr, 10)),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "total_var": tot_var,
            "between_poly_var_frac": between_var / max(tot_var, 1e-8),
            "mean_within_pool_std": float(np.mean(within_stds)),
            "dlnv_quantiles": [float(np.percentile(dlnv_all, q)) for q in (5, 25, 50, 75, 90, 95, 99)],
            "frac_negative_dlnv": float(np.mean(np.asarray(dlnv_all) < 0.0)),
            "sample_vals": arr[:: max(1, len(arr) // 800)].tolist(),
            "sample_dlnv": np.asarray(dlnv_all)[:: max(1, len(dlnv_all) // 1500)].tolist(),
        }

    # Also h11=50 cache values
    h50_vals = []
    h50_dlnv = []
    for p in range(10):
        c = torch.load(STUDY_DIR / "cache" / "h11_50_states" / f"poly{p}.pt", map_location="cpu", weights_only=False)
        v = np.asarray(c["pool_lnV"], dtype=np.float64)
        h50_vals.extend(v[np.isfinite(v)].tolist())
        for g in c["groups"]:
            dv = g["dlnV"][g["feasible"]]
            h50_dlnv.extend(dv[np.isfinite(dv)].tolist())
    arr50 = np.asarray(h50_vals)
    scale_stats["h50"] = {
        "mean": float(arr50.mean()),
        "p10": float(np.percentile(arr50, 10)),
        "p50": float(np.percentile(arr50, 50)),
        "p90": float(np.percentile(arr50, 90)),
        "sample_vals": arr50[:: max(1, len(arr50) // 800)].tolist(),
        "frac_negative_dlnv": float(np.mean(np.asarray(h50_dlnv) < 0.0)),
    }
    return scale_stats


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "lnv_scale_and_variance": measure_lnv_scale_and_variance(),
        "multiface_regularity": {
            "h30": {"1": 0.825, "2": 0.700, "3": 0.600, "5": 0.415625, "8": 0.278125, "-1": 0.296875},
            "h35": {"1": 0.865625, "2": 0.7125, "3": 0.60625, "5": 0.503125, "8": 0.321875, "-1": 0.340625},
            "h50": {"1": 0.885, "2": 0.725, "3": 0.675, "5": 0.530, "8": 0.360, "-1": 0.345},
        },
        "flip_valley": find_intra_face_flip_valley(),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"[SAVED] {OUT_JSON}")


if __name__ == "__main__":
    main()

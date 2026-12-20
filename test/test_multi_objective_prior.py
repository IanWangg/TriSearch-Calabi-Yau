"""Unit and live-rollout smoke tests for multi-objective Zero-Shot Prior (min_mori_cap + max_lightest_axion_f)."""

from pathlib import Path
import math

import numpy as np
import torch

from models.cy_state_surrogate import StateSurrogateV2

H11_20_SAMPLE = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_v1/train/h11_20.samples.jsonl")


def test_max_lightest_axion_f_formula_and_scale_invariance():
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from cytools import Polytope
    from mdp.cy_rollout import load_cy_sample_rows
    from reward_functions.max_lightest_axion_f import lightest_axion_log_decay_constant

    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    poly = Polytope(rows[0]["vertices"])
    tri = poly.triangulate(
        simplices=rows[0]["frst_list"][0]["simplices"],
        include_points_interior_to_facets=False,
        check_input_simplices=False,
    )
    cy = tri.get_cy()
    tip = cy.mori_cone_cap(in_basis=True).dual().tip_of_stretched_cone(c=1, backend="mosek")
    ln_f = lightest_axion_log_decay_constant(cy, tip)
    assert math.isfinite(ln_f) and ln_f < 0.0

    # Cross-check against explicit np.linalg.inv(Kinv) and nullspace vector scaled by 7.3
    h11 = int(cy.h11())
    tau = np.asarray(cy.compute_divisor_volumes(tip, in_basis=False), dtype=np.float64)
    Q_all = np.asarray(cy.glsm_charge_matrix(include_origin=False), dtype=np.float64).T
    order = np.argsort(tau, kind="mergesort")
    chosen = []
    for idx in order:
        cand = Q_all[int(idx)]
        mat = np.vstack(chosen + [cand]) if chosen else cand[None, :]
        if np.linalg.matrix_rank(mat) > len(chosen):
            chosen.append(cand)
        if len(chosen) == h11:
            break
    Q_mat = np.vstack(chosen)
    rhs = np.zeros(h11, dtype=np.float64)
    rhs[-1] = 1.0
    v = np.linalg.solve(Q_mat, rhs)
    omega = 7.3 * v
    K = np.linalg.inv(cy.compute_inverse_kahler_metric(tip))
    f_explicit = math.sqrt(float(omega @ K @ omega)) / (math.sqrt(2.0) * math.pi * abs(float(Q_mat[-1] @ omega)))
    assert abs(ln_f - math.log(f_explicit)) < 1e-10


def test_max_lightest_axion_f_cyopt_h11_60_order_of_magnitude():
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from cytools import Polytope
    from reward_functions.max_lightest_axion_f import lightest_axion_log_decay_constant

    # CYOpt (arXiv:2405.08871) Eq. (4.9) polytope with (h11, h21) = (60, 4)
    v60 = np.array([
        [1, 1, 1, 1, -1, -1, 2, -1, -1, -1, -1, -1, -1],
        [0, 2, 0, 0,  0,  0, 1,  2, -2, -2,  0, -2, -2],
        [0, 0, 2, 0,  0, -2, 1,  0, -2, -2,  2,  2,  0],
        [0, 0, 0, 2, -2,  0, 1, -2,  0,  2, -2,  0,  2],
    ]).T
    poly = Polytope(v60)
    tri = poly.triangulate()
    cy = tri.get_cy()
    assert int(cy.h11()) == 60
    tip = cy.mori_cone_cap(in_basis=True).dual().tip_of_stretched_cone(c=1, backend="mosek")
    ln_f = lightest_axion_log_decay_constant(cy, tip)
    f_gev = math.exp(ln_f) * 2.435e18
    assert 1e13 <= f_gev <= 1e16


def test_multi_objective_rollout_smoke(tmp_path):
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.face_mutation import FaceMutationBeFS
    from eval.algorithm.surrogate_face_befs import (
        CyoptGACachedAlgorithm, SurrogateEnsembleScorer, SurrogateFaceBeFS,
    )
    from eval.rollout import run_rollout
    from mdp.cy_rollout import (
        CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows,
    )
    from reward_functions import get_objective, get_reward, infer_goal

    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    m = StateSurrogateV2(hidden_channels=32, mp_layers=2, use_triangle_dual=False, use_feas_head=False, dropout=0.0).eval()
    ckpt = tmp_path / "dummy_v2.pt"
    torch.save({"model": m.state_dict(), "config": m.model_config}, ckpt)
    scorer = SurrogateEnsembleScorer([ckpt], device="cpu")

    configs = [
        ("min_mori_cap", {"mori_cap_backend": "mosek"}),
        ("max_lightest_axion_f", {}),
    ]
    for obj_name, rw_kwargs in configs:
        reward = get_reward(obj_name, **rw_kwargs)
        objective = get_objective(obj_name, reward=reward)
        goal = infer_goal(obj_name)
        with create_transition_pool(num_workers=1) as pool:
            col = build_cy_rollout_collection(
                rows, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
                transition_pool=pool, include_two_face_metadata=True,
            )
            engine = CYRandomRolloutEngine(
                collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
                reward_function=reward, state_cache_mode="lru", max_hot_states=1000, transition_pool=pool,
            )
            st = col.initial_states[0]
            encoding = CyoptEncoding([st], seed=123, max_points=12, samples=200)
            algos = [
                SurrogateFaceBeFS(
                    name="random_pool_test", mutations_per_parent=4, pool_size=16,
                    mode="random_pool", encoding=encoding,
                ),
                SurrogateFaceBeFS(
                    name="dpp_test", mutations_per_parent=4, pool_size=16,
                    mode="surrogate", selection_rule="dpp", dpp_lambda=1.0, dpp_sigma=0.7,
                    scorer=scorer, encoding=encoding,
                ),
                FaceMutationBeFS(mutations_per_parent=4, encoding=encoding),
                CyoptGACachedAlgorithm(population_size=6, mutation_rate=0.2, elitism=1, encoding=encoding),
            ]
            for algo in algos:
                seen_dnas = []

                def _on_q(ev):
                    if not ev.get("is_initial") and ev.get("status") == "ok":
                        seen_dnas.append(tuple(ev["dna"]))

                res = run_rollout(
                    st, algo, engine, objective_function=objective, objective_goal=goal,
                    batch_objective_function=(lambda states: engine.objective_values(states, obj_name)),
                    objective_budget=12, seed=7, start_index=0, objective_name=obj_name,
                    on_query=_on_q,
                )
                assert res.objective_queries == 12
                assert res.budget_overshoot == 0
                assert len(seen_dnas) == len(set(seen_dnas)) == 12
                assert math.isfinite(res.best_objective)
                if goal == "min":
                    assert res.best_objective <= res.initial_objective
                else:
                    assert res.best_objective >= res.initial_objective
                    if obj_name == "max_lightest_axion_f":
                        assert res.initial_objective < 0.0 and res.best_objective < 0.0

"""Tests for scale-invariant group_ranking_loss and 2-face lossless Axion WGC objectives."""

from pathlib import Path
import math

import numpy as np
import torch

from models.cy_state_surrogate import StateSurrogateV2, group_ranking_loss

H11_20_SAMPLE = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_v1/train/h11_20.samples.jsonl")


def test_group_ranking_loss_affine_scale_invariance():
    torch.manual_seed(0)
    scores = torch.randn(16, requires_grad=True)
    y_base = torch.linspace(-1.0, 1.0, 16)
    y_small = 0.03 * y_base - 0.5  # std ~ 0.018 (well below old 0.5 clamp)
    y_large = 7.5 * y_base + 12.0  # std ~ 4.5

    for mode, gamma in (("pairwise_top", 0.0), ("pairwise_top", 1.5), ("listnet", 0.0)):
        l_base = group_ranking_loss(scores, y_base, mode=mode, top_gamma=gamma)
        l_small = group_ranking_loss(scores, y_small, mode=mode, top_gamma=gamma)
        l_large = group_ranking_loss(scores, y_large, mode=mode, top_gamma=gamma)
        assert torch.allclose(l_base, l_small, atol=1e-5, rtol=1e-5), f"{mode} gamma={gamma}: {l_base} vs {l_small}"
        assert torch.allclose(l_base, l_large, atol=1e-5, rtol=1e-5), f"{mode} gamma={gamma}: {l_base} vs {l_large}"

        g_base = torch.autograd.grad(l_base, scores, retain_graph=True)[0]
        g_small = torch.autograd.grad(l_small, scores, retain_graph=True)[0]
        assert torch.allclose(g_base, g_small, atol=1e-5, rtol=1e-5)

        l_const = group_ranking_loss(scores, torch.full((16,), -0.4), mode=mode, top_gamma=gamma)
        assert l_const.item() == 0.0
        g_const = torch.autograd.grad(l_const, scores, retain_graph=True)[0]
        assert torch.all(g_const == 0.0)


def test_all_wgc_variants_radial_basis_and_two_face_representative_invariance(tmp_path):
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from cytools import Polytope
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer, SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import (
        CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows,
    )
    from mdp.cy_state_record import canonical_simplices, two_face_restrictions
    from reward_functions import get_objective, get_reward, infer_goal
    from reward_functions.max_lightest_axion_f import _stretched_kcup_tip, lightest_axion_log_decay_constant
    from reward_functions.max_lightest_axion_wgc import (
        lightest_axion_log_wgc_product,
        max_basis_axion_log_wgc_product,
        spectral_axion_log_wgc_bound,
    )

    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=2)
    poly = Polytope(rows[0]["vertices"])
    tri = poly.triangulate(
        simplices=rows[0]["frst_list"][0]["simplices"],
        include_points_interior_to_facets=False,
        check_input_simplices=False,
    )
    cy = tri.get_cy()
    tip = _stretched_kcup_tip(cy, "test_wgc")

    # 1. Radial scale invariance t -> lambda * t for all 3 WGC variants
    for fn in (lightest_axion_log_wgc_product, max_basis_axion_log_wgc_product, spectral_axion_log_wgc_bound):
        v1 = fn(cy, tip)
        v2 = fn(cy, 3.7 * tip)
        assert math.isfinite(v1) and abs(v1 - v2) < 1e-10

    # Consistency inequalities: max_sf >= lightest_wgc > ln_f
    v_light = lightest_axion_log_wgc_product(cy, tip)
    v_max = max_basis_axion_log_wgc_product(cy, tip)
    v_spec = spectral_axion_log_wgc_bound(cy, tip)
    ln_f = lightest_axion_log_decay_constant(cy, tip)
    assert v_max >= v_light - 1e-12
    assert v_light > ln_f

    # 2. Exact divisor-basis invariance for spectral WGC under arbitrary invertible B in GL(h11, R)
    h11 = int(cy.h11())
    rng = np.random.default_rng(42)
    B = np.eye(h11) + 0.15 * rng.normal(size=(h11, h11))
    tau = np.asarray(cy.compute_divisor_volumes(tip, in_basis=False), dtype=np.float64)
    Q_all = np.asarray(cy.glsm_charge_matrix(include_origin=False), dtype=np.float64).T
    Kinv = 0.5 * (cy.compute_inverse_kahler_metric(tip) + cy.compute_inverse_kahler_metric(tip).T)
    Q_p = Q_all @ np.linalg.inv(B)
    Kinv_p = B @ Kinv @ B.T
    Kinv_p = 0.5 * (Kinv_p + Kinv_p.T)
    ev_k, ec_k = np.linalg.eigh(Kinv_p)
    Z_T = (Q_p / (math.sqrt(2.0) * tau[:, None])) @ ec_k * np.sqrt(ev_k)[None, :]
    g_p = 0.5 * (Z_T.T @ Z_T + (Z_T.T @ Z_T).T)
    v_spec_basis = -0.5 * math.log(float(np.linalg.eigvalsh(g_p)[0]))
    assert abs(v_spec - v_spec_basis) < 1e-9

    # 3. Exact 2-face representative invariance: rebuild a fresh FRST with the same 2-face restriction
    m = StateSurrogateV2(hidden_channels=32, mp_layers=2, use_triangle_dual=False, use_feas_head=False, dropout=0.0).eval()
    ckpt = tmp_path / "dummy_v2.pt"
    torch.save({"model": m.state_dict(), "config": m.model_config}, ckpt)
    scorer = SurrogateEnsembleScorer([ckpt], device="cpu")

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            rows[:1], include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        st = col.initial_states[0]
        encoding = CyoptEncoding([st], seed=123, max_points=12, samples=200)
        dna0 = tuple(encoding.initial_dna[st.key])
        # Decode a fresh FRST directly from DNA, bypassing the initial-state shortcut
        tri_b = encoding.polytope.dna_to_frst(dna0)
        assert tri_b is not None
        alt_simplices = canonical_simplices(tri_b.simplices())
        assert two_face_restrictions(st.configuration, st.simplices) == two_face_restrictions(
            st.configuration, alt_simplices
        )
        tri_a = poly.triangulate(simplices=list(st.simplices), include_points_interior_to_facets=False, check_input_simplices=False)
        cy_a, cy_b = tri_a.get_cy(), tri_b.get_cy()
        tip_a = _stretched_kcup_tip(cy_a, "rep_a")
        tip_b = _stretched_kcup_tip(cy_b, "rep_b")
        for fn in (lightest_axion_log_wgc_product, max_basis_axion_log_wgc_product, spectral_axion_log_wgc_bound):
            assert abs(fn(cy_a, tip_a) - fn(cy_b, tip_b)) < 1e-8

        # 4. Live Face Quota rollout smoke across all 3 WGC objectives
        for obj_name in ("max_lightest_axion_wgc", "max_wgc_max_sf", "max_wgc_spectral"):
            assert infer_goal(obj_name) == "max"
            reward = get_reward(obj_name)
            objective = get_objective(obj_name, reward=reward)
            engine = CYRandomRolloutEngine(
                collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
                reward_function=reward, state_cache_mode="lru", max_hot_states=1000, transition_pool=pool,
            )
            algo = SurrogateFaceBeFS(
                name=f"quota_{obj_name}", mutations_per_parent=4, pool_size=16,
                mode="surrogate", selection_rule="face_stratified", face_cap=1,
                scorer=scorer, encoding=encoding,
            )
            res = run_rollout(
                st, algo, engine, objective_function=objective, objective_goal="max",
                batch_objective_function=(lambda states, n=obj_name: engine.objective_values(states, n)),
                objective_budget=6, seed=7, start_index=0, objective_name=obj_name,
            )
            assert res.objective_queries == 6
            assert res.budget_overshoot == 0
            assert math.isfinite(res.best_objective) and res.best_objective >= res.initial_objective

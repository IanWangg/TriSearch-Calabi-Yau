"""Tests for scale-invariant group_ranking_loss and 2-face lossless max_lightest_axion_wgc."""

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

        # Degenerate constant group returns zero loss and zero gradient
        l_const = group_ranking_loss(scores, torch.full((16,), -0.4), mode=mode, top_gamma=gamma)
        assert l_const.item() == 0.0
        g_const = torch.autograd.grad(l_const, scores, retain_graph=True)[0]
        assert torch.all(g_const == 0.0)


def test_max_lightest_axion_wgc_radial_invariance_and_rollout(tmp_path):
    from core.cytools_config import configure_cytools
    configure_cytools(worker=True)
    from cytools import Polytope
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer, SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import (
        CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows,
    )
    from reward_functions import get_objective, get_reward, infer_goal
    from reward_functions.max_lightest_axion_f import _stretched_kcup_tip, lightest_axion_log_decay_constant
    from reward_functions.max_lightest_axion_wgc import lightest_axion_log_wgc_product

    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    poly = Polytope(rows[0]["vertices"])
    tri = poly.triangulate(
        simplices=rows[0]["frst_list"][0]["simplices"],
        include_points_interior_to_facets=False,
        check_input_simplices=False,
    )
    cy = tri.get_cy()
    tip = _stretched_kcup_tip(cy, "test_wgc")

    # Radial scale invariance: t -> lambda * t leaves ln(f * S / M_pl) invariant
    v1 = lightest_axion_log_wgc_product(cy, tip)
    v2 = lightest_axion_log_wgc_product(cy, 3.7 * tip)
    assert math.isfinite(v1) and abs(v1 - v2) < 1e-10

    # Consistency with lightest_axion_log_decay_constant: differs by ln(2 * pi * tau_b)
    ln_f = lightest_axion_log_decay_constant(cy, tip)
    assert v1 > ln_f  # since 2 * pi * tau_b > 1 at stretched cone tip

    # Live Face Quota rollout smoke test through reward registry + worker pool
    assert infer_goal("max_lightest_axion_wgc") == "max"
    reward = get_reward("max_lightest_axion_wgc")
    objective = get_objective("max_lightest_axion_wgc", reward=reward)
    m = StateSurrogateV2(hidden_channels=32, mp_layers=2, use_triangle_dual=False, use_feas_head=False, dropout=0.0).eval()
    ckpt = tmp_path / "dummy_v2.pt"
    torch.save({"model": m.state_dict(), "config": m.model_config}, ckpt)
    scorer = SurrogateEnsembleScorer([ckpt], device="cpu")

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
        algo = SurrogateFaceBeFS(
            name="quota_wgc_test", mutations_per_parent=4, pool_size=16,
            mode="surrogate", selection_rule="face_stratified", face_cap=1,
            scorer=scorer, encoding=encoding,
        )
        res = run_rollout(
            st, algo, engine, objective_function=objective, objective_goal="max",
            batch_objective_function=(lambda states: engine.objective_values(states, "max_lightest_axion_wgc")),
            objective_budget=8, seed=7, start_index=0, objective_name="max_lightest_axion_wgc",
        )
        assert res.objective_queries == 8
        assert res.budget_overshoot == 0
        assert math.isfinite(res.best_objective) and res.best_objective >= res.initial_objective

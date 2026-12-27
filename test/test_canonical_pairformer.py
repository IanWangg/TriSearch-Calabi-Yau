"""Unit, invariance, mixed-scale batching, gradient, latency, and rollout tests for CanonicalCYPairformer (v3)."""

from itertools import combinations, product
from pathlib import Path
import math
import time

import numpy as np
import pytest
import torch

from core.canonical_two_face_geometry import (
    CanonicalStateBuilder,
    CanonicalStateData,
    collate_canonical_states,
    pack_compact_canonical_state,
    pack_static_canonical,
)
from core.cy_two_face_data import build_two_face_data
from models.canonical_cy_pairformer import CanonicalCYPairformer
from models.cy_state_surrogate import build_surrogate_from_config, group_ranking_loss


class _Cfg:
    def __init__(self, labels, points):
        self.labels = tuple(labels)
        self.points = tuple(points)
        self.two_face_labels = ()


def _cube_two_face_data(order_seed=None, transform=None, flip_first=False):
    pts = [[1 if (lbl >> k) & 1 else -1 for k in range(4)] for lbl in range(16)]
    squares = []
    for i, j in combinations(range(4), 2):
        others = [k for k in range(4) if k not in (i, j)]
        for fixed in product((-1, 1), repeat=2):
            cyc = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                v = [0, 0, 0, 0]
                v[i], v[j], v[others[0]], v[others[1]] = a, b, fixed[0], fixed[1]
                cyc.append(pts.index(v))
            squares.append(tuple(cyc))
    labels = list(range(16))
    if order_seed is not None:
        rng = np.random.default_rng(order_seed)
        labels = [int(v) for v in rng.permutation(16)]
        squares = [squares[k] for k in rng.permutation(len(squares))]
    restrictions = []
    for idx, (a, b, c, d) in enumerate(squares):
        tris = ((tuple(sorted((a, b, d))), tuple(sorted((b, c, d))))
                if (flip_first and idx == 0)
                else (tuple(sorted((a, b, c))), tuple(sorted((a, c, d)))))
        restrictions.append((tuple(sorted((a, b, c, d))), tris))
    data = build_two_face_data(_Cfg(labels, [pts[l] for l in labels]), tuple(restrictions), ())
    if transform is not None:
        data.x = data.x @ torch.as_tensor(transform, dtype=data.x.dtype).T
    return data


def _signed_permutation(rng):
    u = np.zeros((4, 4), dtype=np.int64)
    u[np.arange(4), rng.permutation(4)] = rng.choice([-1, 1], size=4)
    return u


def _shear(i, j, s):
    u = np.eye(4, dtype=np.int64)
    u[i, j] += s
    return u

H11_20_SAMPLE = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_v1/train/h11_20.samples.jsonl")
H11_35_SAMPLE = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_large_v1/train/h11_35.samples.jsonl")


def test_canonical_pairformer_gl4z_permutation_and_qbasis_invariance():
    torch.manual_seed(11)
    model = CanonicalCYPairformer(
        hidden_channels=32, pair_channels=16, num_layers=2, num_heads=4, spectral_channels=4, dropout=0.0,
    ).eval()
    builder = CanonicalStateBuilder()

    base = builder.build_from_two_face_data("cube_base", _cube_two_face_data())
    assert isinstance(base, CanonicalStateData)
    assert base.num_points == 16 and base.h_dim == 12
    # Pi_Q is an exact orthogonal projector with spectral norm 1 and trace h_dim
    pi_np = base.pi_q.numpy()
    np.testing.assert_allclose(pi_np @ pi_np, pi_np, atol=1e-5)
    assert abs(float(np.trace(pi_np)) - base.h_dim) < 1e-4

    with torch.no_grad():
        s0, _, e0 = model(collate_canonical_states([base]))

    # 1. Exact GL(4,Z) invariance (shears + signed permutations) & node/face relabeling invariance
    rng = np.random.default_rng(7)
    transforms = [
        _shear(0, 2, -2),
        _shear(3, 1, 3) @ _shear(1, 0, -1),
        _signed_permutation(rng),
        _signed_permutation(rng) @ _shear(2, 3, 2),
    ]
    for idx, u in enumerate(transforms):
        g_u = builder.build_from_two_face_data(
            f"cube_u_{idx}", _cube_two_face_data(order_seed=100 + idx, transform=u),
        )
        with torch.no_grad():
            su, _, eu = model(collate_canonical_states([g_u]))
        assert abs(su.item() - s0.item()) < 1e-4, f"GL(4,Z)+perm drift: {su.item()} vs {s0.item()}"
        assert (eu - e0).abs().max().item() < 1e-4

    # 2. Exact O(h) orthogonal basis invariance of Q_basis in spectral readout
    q_rand, _ = np.linalg.qr(rng.normal(size=(base.h_dim, base.h_dim)))
    base_rot = CanonicalStateData(
        pairings=base.pairings.clone(),
        pi_q=base.pi_q.clone(),
        q_basis=torch.from_numpy((q_rand @ base.q_basis.numpy()).astype(np.float32)),
        tri_points=base.tri_points.clone(),
        tri_kappa=base.tri_kappa.clone(),
        tri_facets=base.tri_facets.clone(),
        circuit_points=base.circuit_points.clone(),
        circuit_alpha=base.circuit_alpha.clone(),
        num_points=base.num_points,
        num_facets=base.num_facets,
        h_dim=base.h_dim,
        num_triangles=base.num_triangles,
        num_circuits=base.num_circuits,
    )
    with torch.no_grad():
        sr, _, er = model(collate_canonical_states([base_rot]))
    assert abs(sr.item() - s0.item()) < 1e-5
    assert (er - e0).abs().max().item() < 1e-5

    # 3. Sensitivity: flipping one face changes the canonical state and score
    flipped = builder.build_from_two_face_data("cube_flip", _cube_two_face_data(flip_first=True))
    with torch.no_grad():
        sf, _, _ = model(collate_canonical_states([flipped]))
    assert abs(sf.item() - s0.item()) > 1e-6


def test_canonical_pairformer_mixed_scale_batch_consistency_incremental_and_gradients():
    from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from mdp.cy_state_record import two_face_restrictions

    rows_20 = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    rows_35 = load_cy_sample_rows(str(H11_35_SAMPLE), max_rows=1)
    builder = CanonicalStateBuilder()

    with create_transition_pool(num_workers=1) as pool:
        col20 = build_cy_rollout_collection(
            rows_20, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        col35 = build_cy_rollout_collection(
            rows_35, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        st20 = col20.initial_states[0]
        st35 = col35.initial_states[0]
        g20 = builder.build_from_state(st20)
        g35 = builder.build_from_state(st35)

        # Incremental single-face build matches full rebuild exactly
        rest20 = two_face_restrictions(st20.configuration, st20.simplices)
        inc20 = builder.build_parent_and_children_from_restrictions(
            st20.configuration, rest20, [(0, rest20[0][1])]
        )[0]
        assert torch.equal(g20.tri_points, inc20.tri_points)
        assert torch.equal(g20.circuit_points, inc20.circuit_points)
        assert torch.allclose(g20.circuit_alpha, inc20.circuit_alpha)

        # Compact pack + collate matches unbatched CanonicalStateData
        st_map = {
            20: pack_static_canonical(builder.get_static_from_configuration(st20.configuration)),
            35: pack_static_canonical(builder.get_static_from_configuration(st35.configuration)),
        }
        packed = [pack_compact_canonical_state(g20, 20), pack_compact_canonical_state(g35, 35)]

    torch.manual_seed(3)
    model = CanonicalCYPairformer(
        hidden_channels=32, pair_channels=16, num_layers=2, num_heads=4, spectral_channels=4, dropout=0.0,
    ).eval()
    with torch.no_grad():
        s20, _, e20 = model(collate_canonical_states([g20]))
        s35, _, e35 = model(collate_canonical_states([g35]))
        sb, _, eb = model(collate_canonical_states([g20, g35]))
        sp, _, ep = model(collate_canonical_states(packed, static_by_poly=st_map))

    # Zero padding leakage across mixed h11=20 and h11=35 in the same batch
    assert abs(sb[0].item() - s20.item()) < 1e-4
    assert abs(sb[1].item() - s35.item()) < 1e-4
    assert (eb[0] - e20[0]).abs().max().item() < 1e-4
    assert (eb[1] - e35[0]).abs().max().item() < 1e-4
    assert (sp - sb).abs().max().item() < 1e-6

    # Finite gradients through eigvalsh + Gap-only group_ranking_loss
    model.train()
    batch_tr = collate_canonical_states([g20, g35])
    scores, _, _ = model(batch_tr)
    loss = group_ranking_loss(scores, torch.tensor([0.10, 0.25]), mode="pairwise_top", top_gamma=0.0)
    model.zero_grad()
    loss.backward()
    n_with_grad = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            if p.grad.abs().sum().item() > 0:
                n_with_grad += 1
    assert n_with_grad >= 20


def test_canonical_pairformer_face_quota_rollout_and_gpu_latency(tmp_path):
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer, SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from mdp.cy_state_record import two_face_restrictions
    from reward_functions import get_objective, get_reward

    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    model = CanonicalCYPairformer(
        hidden_channels=64, pair_channels=32, num_layers=4, num_heads=4, spectral_channels=6, dropout=0.0,
    ).eval()
    ckpt = tmp_path / "dummy_v3.pt"
    torch.save({"model": model.state_dict(), "config": model.model_config}, ckpt)

    reloaded = build_surrogate_from_config(model.model_config, device="cpu")
    reloaded.load_state_dict(model.state_dict())

    scorer = SurrogateEnsembleScorer([ckpt], device="cpu")
    reward = get_reward("max_lightest_axion_wgc")
    objective = get_objective("max_lightest_axion_wgc", reward=reward)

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
            name="quota_v3_test", mutations_per_parent=4, pool_size=16,
            mode="surrogate", selection_rule="face_stratified", face_cap=1,
            scorer=scorer, encoding=encoding,
        )
        res = run_rollout(
            st, algo, engine, objective_function=objective, objective_goal="max",
            batch_objective_function=(lambda states: engine.objective_values(states, "max_lightest_axion_wgc")),
            objective_budget=6, seed=7, start_index=0, objective_name="max_lightest_axion_wgc",
        )
        assert res.objective_queries == 6 and res.budget_overshoot == 0
        assert math.isfinite(res.best_objective) and res.best_objective >= res.initial_objective

    # GPU latency benchmark for 128 candidates at h11=35 (using visible cuda:0 only)
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        model_gpu = model.to(device).eval()
        builder = CanonicalStateBuilder()
        rows35 = load_cy_sample_rows(str(H11_35_SAMPLE), max_rows=1)
        with create_transition_pool(num_workers=1) as pool:
            col35 = build_cy_rollout_collection(
                rows35, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
                transition_pool=pool, include_two_face_metadata=True,
            )
            st35 = col35.initial_states[0]
            rest35 = two_face_restrictions(st35.configuration, st35.simplices)
        muts = [(0, rest35[0][1])] * 128
        warm = builder.build_parent_and_children_from_restrictions(st35.configuration, rest35, muts[:16])
        with torch.no_grad():
            _ = model_gpu(collate_canonical_states(warm).to(device))
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        graphs = builder.build_parent_and_children_from_restrictions(st35.configuration, rest35, muts)
        batch = collate_canonical_states(graphs).to(device)
        with torch.no_grad():
            sc, _, _ = model_gpu(batch)
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[v3_latency_128_h11_35] {elapsed_ms:.1f} ms")
        assert sc.shape == (128,) and torch.isfinite(sc).all()
        assert elapsed_ms < 250.0, f"v3 128-candidate build+forward took {elapsed_ms:.1f} ms"


def test_canonical_pairformer_v35_invariance_group_delta_and_gradients():
    """Verify V3.5 (no sizes + Mori Gram R^T R + Group-Centered Node Delta) invariances and grads."""
    torch.manual_seed(17)
    model = CanonicalCYPairformer(
        hidden_channels=32, pair_channels=16, num_layers=2, num_heads=4, spectral_channels=4, dropout=0.0,
        use_size_scalars=False, use_mori_gram=True, use_group_centered_delta=True,
    ).eval()
    # Config round-trip
    rebuilt = build_surrogate_from_config(model.model_config, device="cpu")
    rebuilt.load_state_dict(model.state_dict())

    builder = CanonicalStateBuilder()
    g0 = builder.build_from_two_face_data("v35_base", _cube_two_face_data(flip_first=False))
    g1 = builder.build_from_two_face_data("v35_flip", _cube_two_face_data(flip_first=True))

    # 1. Singleton groups produce identical output to group_ids=None (delta == 0.0)
    with torch.no_grad():
        s_none, _, e_none = model(collate_canonical_states([g0, g1]))
        s_sing, _, _ = model(collate_canonical_states([g0, g1]), group_ids=torch.tensor([0, 1]))
        s_grp, _, e_grp = model(collate_canonical_states([g0, g1]), group_ids=torch.tensor([0, 0]))
        s_rev, _, _ = model(collate_canonical_states([g1, g0]), group_ids=torch.tensor([0, 0]))

    assert torch.allclose(s_none, s_sing, atol=1e-6)
    # Embeddings remain strictly pool-independent; scores differ when group-centered delta is active
    assert torch.allclose(e_none, e_grp, atol=1e-6)
    assert not torch.allclose(s_none, s_grp, atol=1e-6)
    # Candidate-order equivariance
    assert abs(s_grp[0].item() - s_rev[1].item()) < 1e-5
    assert abs(s_grp[1].item() - s_rev[0].item()) < 1e-5

    # 2. Exact GL(4,Z) + shared node/face relabeling invariance on a multi-candidate group
    rng = np.random.default_rng(23)
    u = _signed_permutation(rng) @ _shear(1, 3, -2)
    d0_raw = _cube_two_face_data(flip_first=False)
    d1_raw = _cube_two_face_data(flip_first=True)
    u_t = torch.as_tensor(u, dtype=d0_raw.x.dtype)
    d0_u = d0_raw.clone(); d0_u.x = d0_raw.x @ u_t.T
    d1_u = d1_raw.clone(); d1_u.x = d1_raw.x @ u_t.T
    g0_u = builder.build_from_two_face_data("v35_u0", d0_u)
    g1_u = builder.build_from_two_face_data("v35_u1", d1_u)
    # Also test shared point-index permutation invariance across the group
    perm = torch.from_numpy(rng.permutation(g0_u.num_points).astype(np.int64))
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(g0_u.num_points)
    def _permute_state(st):
        return CanonicalStateData(
            pairings=st.pairings[perm],
            pi_q=st.pi_q[perm][:, perm],
            q_basis=st.q_basis[:, perm],
            tri_points=inv_perm[st.tri_points],
            tri_kappa=st.tri_kappa.clone(),
            tri_facets=st.tri_facets.clone(),
            circuit_points=inv_perm[st.circuit_points],
            circuit_alpha=st.circuit_alpha.clone(),
            num_points=st.num_points, num_facets=st.num_facets, h_dim=st.h_dim,
            num_triangles=st.num_triangles, num_circuits=st.num_circuits,
        )
    with torch.no_grad():
        s_u, _, e_u = model(collate_canonical_states([_permute_state(g0_u), _permute_state(g1_u)]), group_ids=torch.tensor([0, 0]))
    assert torch.allclose(s_grp, s_u, atol=1e-4), f"V3.5 GL(4,Z)+perm drift: {s_grp} vs {s_u}"
    assert torch.allclose(e_grp, e_u, atol=1e-4)

    # 3. Finite gradients through Mori Gram + Group-Centered Delta + Spectral Readout
    model.train()
    batch = collate_canonical_states([g0, g1])
    sc, _, _ = model(batch, group_ids=torch.tensor([0, 0]))
    loss = group_ranking_loss(sc, torch.tensor([0.1, 0.4]), mode="pairwise_top", top_gamma=0.0)
    model.zero_grad()
    loss.backward()
    assert model.delta_scale.grad is not None and torch.isfinite(model.delta_scale.grad).all()
    assert model.delta_scale.grad.abs().item() > 0.0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_prior_anchor_online_ranker_invariance_and_adaptation():
    from eval.algorithm.online_ranker import PriorAnchorOnlineRanker

    rng = np.random.default_rng(42)
    n, d, L = 80, 16, 6
    embs = rng.normal(size=(n, d)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    dnas = [tuple(int(x) for x in rng.integers(0, 4, size=L)) for _ in range(n)]
    true_w = rng.normal(size=d)
    # True utility driven by embedding + one strong face allele (pos=0, val=2)
    u = embs @ true_w + np.array([1.5 if dna[0] == 2 else 0.0 for dna in dnas])
    # Deliberately anti-correlated bad zero-shot prior
    bad_prior = -0.8 * u + 0.2 * rng.normal(size=n)

    # 1. Below min_samples, returns exact raw prior scores
    rk_small = PriorAnchorOnlineRanker(mode="emb_face", min_samples=16)
    rk_small.observe_batch(bad_prior[:8], embs[:8], dnas[:8], u[:8])
    rk_small.fit()
    np.testing.assert_allclose(rk_small.predict(bad_prior[8:16], embs[8:16], dnas[8:16]), bad_prior[8:16])

    # 2. Scale/shift invariance to u -> 50 * u - 1000
    rk1 = PriorAnchorOnlineRanker(mode="emb_face", lam_beta=0.05, lam_w=0.25, lam_b=0.50)
    rk2 = PriorAnchorOnlineRanker(mode="emb_face", lam_beta=0.05, lam_w=0.25, lam_b=0.50)
    rk1.observe_batch(bad_prior[:50], embs[:50], dnas[:50], u[:50])
    rk2.observe_batch(bad_prior[:50], embs[:50], dnas[:50], 50.0 * u[:50] - 1000.0)
    rk1.fit()
    rk2.fit()
    p1 = rk1.predict(bad_prior[50:], embs[50:], dnas[50:])
    p2 = rk2.predict(bad_prior[50:], embs[50:], dnas[50:])
    np.testing.assert_allclose(p1, p2, atol=1e-4)

    # 3. Recovers strong positive correlation on held-out 30 states despite anti-correlated prior
    from scipy.stats import spearmanr
    rho_prior = float(spearmanr(bad_prior[50:], u[50:]).statistic)
    rho_adapt = float(spearmanr(p1, u[50:]).statistic)
    assert rho_prior < -0.5 and rho_adapt > 0.7, f"Expected adaptation rescue: prior={rho_prior:.3f}, adapt={rho_adapt:.3f}"


def test_multiface_seeding_crossover_and_online_ranker_rollout(tmp_path):
    """Verify fair Multi-Face Seeding + Crossover + Online Ranker rollout for CYJump and Uniform Jump."""
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer, SurrogateFaceBeFS
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from reward_functions import get_objective, get_reward

    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    model = CanonicalCYPairformer(
        hidden_channels=32, pair_channels=16, num_layers=2, num_heads=4, spectral_channels=4, dropout=0.0,
        use_size_scalars=False, use_mori_gram=True, use_group_centered_delta=True,
    ).eval()
    ckpt = tmp_path / "dummy_v35.pt"
    torch.save({"model": model.state_dict(), "config": model.model_config}, ckpt)
    scorer = SurrogateEnsembleScorer([ckpt], device="cpu")
    reward = get_reward("max_lightest_axion_wgc")
    objective = get_objective("max_lightest_axion_wgc", reward=reward)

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

        # 1. CYJump with Multi-Face Seeding + Crossover + Online Adaptation
        algo_cj = SurrogateFaceBeFS(
            name="cyjump_mf_online_test", mutations_per_parent=4, pool_size=16,
            mode="surrogate", selection_rule="face_stratified", face_cap=1,
            crossover_fraction=0.25, crossover_cap=2,
            init_seed_count=4, init_seed_pool_size=16,
            online_mode="emb_face", online_min_samples=4,
            utility_fn=lambda v: float(v),
            scorer=scorer, encoding=encoding,
        )
        res_cj = run_rollout(
            st, algo_cj, engine, objective_function=objective, objective_goal="max",
            batch_objective_function=(lambda states: engine.objective_values(states, "max_lightest_axion_wgc")),
            objective_budget=12, seed=7, start_index=0, objective_name="max_lightest_axion_wgc",
        )
        assert res_cj.objective_queries == 12 and res_cj.budget_overshoot == 0
        assert any(c["kind"] == "seed_multiface" for c in algo_cj.candidate_log)

        # 2. Strict zero-prior Uniform Jump using the exact same seeding + crossover skeleton
        algo_unif = SurrogateFaceBeFS(
            name="uniform_mf_test", mutations_per_parent=4, pool_size=16,
            mode="random_pool", selection_rule="uniform",
            crossover_fraction=0.25,
            init_seed_count=4, init_seed_pool_size=16,
            encoding=encoding,
        )
        res_unif = run_rollout(
            st, algo_unif, engine, objective_function=objective, objective_goal="max",
            batch_objective_function=(lambda states: engine.objective_values(states, "max_lightest_axion_wgc")),
            objective_budget=12, seed=7, start_index=0, objective_name="max_lightest_axion_wgc",
        )
        assert res_unif.objective_queries == 12 and res_unif.budget_overshoot == 0
        assert abs(res_cj.initial_objective - res_unif.initial_objective) < 1e-12
        assert any(c["kind"] == "seed_multiface" for c in algo_unif.candidate_log)


def test_canonical_pairformer_extensive_invariance_and_gradients():
    """Verify V3_Extensive (pure unary extensive divisor potential) batch-independence, GL(4,Z) invariance, and grads."""
    torch.manual_seed(23)
    model = CanonicalCYPairformer(
        hidden_channels=32, pair_channels=16, num_layers=2, num_heads=4, spectral_channels=4, dropout=0.0,
        use_size_scalars=False, use_mori_gram=True, use_group_centered_delta=False, use_extensive_node_head=True,
    ).eval()
    rebuilt = build_surrogate_from_config(model.model_config, device="cpu")
    rebuilt.load_state_dict(model.state_dict())

    builder = CanonicalStateBuilder()
    d0 = _cube_two_face_data(flip_first=False)
    d1 = _cube_two_face_data(flip_first=True)
    rng = np.random.default_rng(31)
    u_t = torch.as_tensor(_signed_permutation(rng) @ _shear(1, 3, -2), dtype=d1.x.dtype)
    d1_tr = d1.clone()
    d1_tr.x = d1.x @ u_t.T
    g0 = builder.build_from_two_face_data("ext_base", d0)
    g1 = builder.build_from_two_face_data("ext_flip", d1)
    g1_tr = builder.build_from_two_face_data("ext_flip_tr", d1_tr)

    with torch.no_grad():
        s0_single, _, _ = model(collate_canonical_states([g0]))
        s1_single, _, _ = model(collate_canonical_states([g1]))
        s_pair, _, _ = model(collate_canonical_states([g0, g1]))
        s1_tr, _, _ = rebuilt(collate_canonical_states([g1_tr]))

    assert torch.allclose(s_pair[0], s0_single[0], atol=1e-5)
    assert torch.allclose(s_pair[1], s1_single[0], atol=1e-5)
    assert torch.allclose(s1_tr[0], s1_single[0], atol=1e-4)

    model.train()
    emb, h, _, _ = model.encode_backbone(collate_canonical_states([g0, g1]))
    su = model.score_head(emb).squeeze(-1)
    se = model.score_extensive_from_nodes(h, collate_canonical_states([g0, g1]).pt_mask)
    (su.sum() + (su + se).sum()).backward()
    assert model.extensive_scale.grad is not None
    assert model.node_pot_head[0].weight.grad is not None


def test_single_model_surrogate_scorer_api(tmp_path):
    """Verify SurrogateScorer accepts a single checkpoint path directly and matches legacy list input."""
    from eval.algorithm.surrogate_face_befs import SurrogateEnsembleScorer, SurrogateScorer

    assert SurrogateEnsembleScorer is SurrogateScorer
    model = CanonicalCYPairformer(
        hidden_channels=32, pair_channels=16, num_layers=2, num_heads=4, spectral_channels=4, dropout=0.0,
    ).eval()
    ckpt = tmp_path / "single_v3.pt"
    torch.save({"model": model.state_dict(), "config": model.model_config}, ckpt)

    sc_path = SurrogateScorer(ckpt, device="cpu")
    sc_str = SurrogateScorer(str(ckpt), device="cpu")
    sc_list = SurrogateScorer([ckpt], device="cpu")
    builder = CanonicalStateBuilder()
    gs = [
        builder.build_from_two_face_data("sm_a", _cube_two_face_data(flip_first=False)),
        builder.build_from_two_face_data("sm_b", _cube_two_face_data(flip_first=True)),
    ]
    a, _, _, _ = sc_path._score_graphs(gs)
    b, _, _, _ = sc_str._score_graphs(gs)
    c, _, _, _ = sc_list._score_graphs(gs)
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(a, c, atol=1e-12)





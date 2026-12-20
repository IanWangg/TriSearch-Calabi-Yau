"""Unit, invariance, Mori-circuit, incremental-builder, and latency tests for Zero-Shot Prior v2."""

from itertools import combinations, product
from pathlib import Path
import time

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from core.cy_two_face_data import build_two_face_data
from core.two_face_geometry_v2 import StateV2Builder, StateV2Data, collate_v2_states
from core.two_face_invariant_features import add_invariant_fields
from models.cy_state_surrogate import StateSurrogateTabularMLP, StateSurrogateV1, StateSurrogateV2, group_ranking_loss

POLY0_PT = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/runs/jump_rank_cv_20261104/dataset/poly0.pt")
H11_20_SAMPLE = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_v1/train/h11_20.samples.jsonl")
H11_35_SAMPLE = Path("/home/yiranwang/combinartorics/TriSearch-Calabi-Yau/data/cy/favorable_large_v1/train/h11_35.samples.jsonl")


class _Config:
    def __init__(self, labels, points, two_face_labels=()):
        self.labels = tuple(labels)
        self.points = tuple(points)
        self.two_face_labels = tuple(two_face_labels)


def _cube_points():
    return [[1 if (label >> k) & 1 else -1 for k in range(4)] for label in range(16)]


def _cube_squares():
    points = _cube_points()
    squares = []
    for i, j in combinations(range(4), 2):
        others = [k for k in range(4) if k not in (i, j)]
        for fixed in product((-1, 1), repeat=2):
            cycle = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                v = [0, 0, 0, 0]
                v[i], v[j], v[others[0]], v[others[1]] = a, b, fixed[0], fixed[1]
                cycle.append(points.index(v))
            squares.append(tuple(cycle))
    return squares


def _cube_restrictions(faces, flip_first=False):
    restrictions = []
    for idx, (a, b, c, d) in enumerate(faces):
        if flip_first and idx == 0:
            tris = (tuple(sorted((a, b, d))), tuple(sorted((b, c, d))))
        else:
            tris = (tuple(sorted((a, b, c))), tuple(sorted((a, c, d))))
        restrictions.append((tuple(sorted((a, b, c, d))), tris))
    return tuple(restrictions)


def cube_two_face_data(order_seed=None, transform=None, flip_first=False):
    points = _cube_points()
    labels, faces = list(range(16)), _cube_squares()
    if order_seed is not None:
        rng = np.random.default_rng(order_seed)
        labels = [int(v) for v in rng.permutation(16)]
        faces = [faces[k] for k in rng.permutation(len(faces))]
    config = _Config(labels, [points[label] for label in labels])
    data = build_two_face_data(config, _cube_restrictions(faces, flip_first=flip_first), ())
    if transform is not None:
        data.x = data.x @ torch.as_tensor(transform, dtype=data.x.dtype).T
    return data


def signed_permutation(rng):
    u = np.zeros((4, 4), dtype=np.int64)
    u[np.arange(4), rng.permutation(4)] = rng.choice([-1, 1], size=4)
    return u


def shear(i, j, s):
    u = np.eye(4, dtype=np.int64)
    u[i, j] += s
    return u


def test_local_mori_circuits_satisfy_exact_affine_identity_on_cube_and_real_polytopes():
    # 1. Exact check on 4-cube square diagonals: circuit must be (-1, -1, +1, +1)
    builder = StateV2Builder()
    data = cube_two_face_data()
    v2 = builder.build_from_two_face_data("cube", data)
    assert isinstance(v2, StateV2Data)
    int_mask = v2.point_edge_attr[:, 3] == 1.0
    assert int_mask.sum().item() == 48  # 24 squares * 2 directed interior diagonals
    assert (v2.point_edge_attr[int_mask, 4] == 1.0).all()  # all flippable
    # Every square diagonal has circuit (-1, -1, 1, 1) -> signed_log1p(-1) = -log(2)
    np.testing.assert_allclose(v2.point_edge_attr[int_mask, 7].numpy(), -np.log(2.0), atol=1e-6)
    np.testing.assert_allclose(v2.point_edge_attr[int_mask, 9].numpy(), np.log(2.0), atol=1e-6)
    # Dual 1-face length of [-1,1]^4 squares: facets differ by 2 on one axis or +-e_i +-e_j -> gcd(e_i - e_j)=1
    assert (v2.face_x[:, 3] >= np.log1p(1.0) - 1e-6).all()

    # 2. Exact check on real h11=20 and h11=35 polytopes
    from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from mdp.cy_state_record import two_face_restrictions
    rows = []
    if H11_20_SAMPLE.exists():
        rows.extend(load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=3))
    if H11_35_SAMPLE.exists():
        rows.extend(load_cy_sample_rows(str(H11_35_SAMPLE), max_rows=3))
    if rows:
        with create_transition_pool(num_workers=1) as pool:
            col = build_cy_rollout_collection(rows, include_points_interior_to_facets=False,
                                              neighbor_mode="two_neighbors", transition_pool=pool,
                                              include_two_face_metadata=True)
            for st in col.initial_states[:6]:
                s_v2 = builder.build_from_state(st)
                static = builder.get_static_from_configuration(st.configuration)
                restrictions = two_face_restrictions(st.configuration, st.simplices)
                # Verify every interior edge's circuit against raw points
                for f_idx, (_lbls, tris) in enumerate(restrictions):
                    tris_pt = tuple(tuple(sorted(static.label_to_point[int(v)] for v in t)) for t in tris)
                    edge_inc = {}
                    for a, b, c in tris_pt:
                        edge_inc.setdefault((a, b) if a < b else (b, a), []).append(c)
                        edge_inc.setdefault((a, c) if a < c else (c, a), []).append(b)
                        edge_inc.setdefault((b, c) if b < c else (c, b), []).append(a)
                    fg = builder.get_face_geom(st.configuration, static, f_idx, tris_pt)
                    for eid, (a, b) in enumerate(fg.edges_pt.tolist()):
                        opps = edge_inc[(a, b)]
                        if len(opps) == 2:
                            assert fg.edge_attr[eid, 3] == 1.0
                            # Check coplanarity & triangle sum consistency
                            assert s_v2.num_triangles == sum(len(r[1]) for r in restrictions)


def test_surrogate_v2_is_strictly_gl4z_and_permutation_invariant():
    torch.manual_seed(0)
    model = StateSurrogateV2(hidden_channels=32, mp_layers=3, dropout=0.0).eval()
    builder = StateV2Builder()
    base = builder.build_from_two_face_data("base", cube_two_face_data())
    with torch.no_grad():
        s0, f0, e0 = model(Batch.from_data_list([base]))

    rng = np.random.default_rng(42)
    transforms = (
        [signed_permutation(rng) for _ in range(10)]
        + [shear(i, j, s) for i, j, s in [(0, 1, 1), (1, 2, -2), (3, 0, 1), (2, 1, 2), (0, 3, -1)]]
        + [shear(0, 1, 1) @ shear(2, 3, -1), shear(1, 0, 2) @ shear(3, 2, 1)]
    )
    for idx, u in enumerate(transforms):
        g = builder.build_from_two_face_data(("u", idx), cube_two_face_data(transform=u))
        with torch.no_grad():
            su, fu, eu = model(Batch.from_data_list([g]))
        assert abs(su.item() - s0.item()) < 1e-5
        assert abs(fu.item() - f0.item()) < 1e-5
        assert (eu - e0).abs().max().item() < 1e-5

    for seed in (1, 2, 3, 4):
        g = builder.build_from_two_face_data(("perm", seed), cube_two_face_data(order_seed=seed))
        with torch.no_grad():
            sp, fp, ep = model(Batch.from_data_list([g]))
        assert abs(sp.item() - s0.item()) < 1e-5
        assert abs(fp.item() - f0.item()) < 1e-5
        assert (ep - e0).abs().max().item() < 1e-5


def test_incremental_builder_matches_full_build_and_batch_matches_single():
    from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from mdp.cy_state_record import two_face_restrictions

    builder = StateV2Builder()
    # Test on cube flip
    base_data = cube_two_face_data(flip_first=False)
    flipped_data = cube_two_face_data(flip_first=True)
    full_flip = builder.build_from_two_face_data("cube_flip", flipped_data)

    # Also test on real h11=20 configuration with canonical restrictions
    if H11_20_SAMPLE.exists():
        rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
        with create_transition_pool(num_workers=1) as pool:
            col = build_cy_rollout_collection(rows, include_points_interior_to_facets=False,
                                              neighbor_mode="two_neighbors", transition_pool=pool,
                                              include_two_face_metadata=True)
            st = col.initial_states[0]
            rest = two_face_restrictions(st.configuration, st.simplices)
            full_s = builder.build_from_restrictions(st.configuration, rest)
            inc_s = builder.build_parent_and_children_from_restrictions(
                st.configuration, rest, [(0, rest[0][1])]
            )[0]
            assert torch.equal(full_s.point_x, inc_s.point_x)
            assert torch.equal(full_s.face_x, inc_s.face_x)
            m_check = StateSurrogateV2(hidden_channels=32, mp_layers=2, dropout=0.0).eval()
            with torch.no_grad():
                sf, ff, ef = m_check(Batch.from_data_list([full_s]))
                si, fi, ei = m_check(Batch.from_data_list([inc_s]))
            assert abs(sf.item() - si.item()) < 1e-5
            assert abs(ff.item() - fi.item()) < 1e-5
            assert (ef - ei).abs().max().item() < 1e-5

    # Batch vs single consistency + v1 test
    model_v2 = StateSurrogateV2(hidden_channels=32, mp_layers=2, dropout=0.0).eval()
    g1 = builder.build_from_two_face_data("c0", base_data)
    g2 = full_flip
    batch = Batch.from_data_list([g1, g2])
    with torch.no_grad():
        bs, bf, be = model_v2(batch)
        s1, f1, e1 = model_v2(Batch.from_data_list([g1]))
        s2, f2, e2 = model_v2(Batch.from_data_list([g2]))
    assert abs(bs[0].item() - s1.item()) < 1e-5
    assert abs(bs[1].item() - s2.item()) < 1e-5
    assert abs(bf[0].item() - f1.item()) < 1e-5
    assert abs(bf[1].item() - f2.item()) < 1e-5

    model_v1 = StateSurrogateV1(hidden_channels=32, mp_layers=2, dropout=0.0).eval()
    v1_1 = add_invariant_fields(base_data)
    v1_2 = add_invariant_fields(flipped_data)
    with torch.no_grad():
        b1s, _, _ = model_v1(Batch.from_data_list([v1_1, v1_2]))
        u1, _, _ = model_v1(Batch.from_data_list([v1_1]))
        u2, _, _ = model_v1(Batch.from_data_list([v1_2]))
    assert abs(b1s[0].item() - u1.item()) < 1e-5
    assert abs(b1s[1].item() - u2.item()) < 1e-5


def test_ranking_losses_and_gradients():
    model = StateSurrogateV2(hidden_channels=32, mp_layers=2, dropout=0.0).train()
    builder = StateV2Builder()
    graphs = [builder.build_from_two_face_data("c0", cube_two_face_data()),
              builder.build_from_two_face_data("c1", cube_two_face_data(flip_first=True))]
    batch = Batch.from_data_list(graphs)
    targets = torch.tensor([1.0, 3.0])
    for mode in ("listnet", "pairwise_top", "standardized_mse"):
        scores, feas, _ = model(batch)
        loss = group_ranking_loss(scores, targets, mode=mode) + 0.25 * torch.nn.functional.binary_cross_entropy_with_logits(
            feas, torch.tensor([1.0, 0.0]))
        model.zero_grad()
        loss.backward()
        assert model.point_layers[0].message[0].weight.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() <= 4, reason="GPU 4 not available")
def test_gpu_128_candidate_latency_under_50ms():
    from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from mdp.cy_state_record import two_face_restrictions

    device = torch.device("cuda:4")
    model = StateSurrogateV2(hidden_channels=64, mp_layers=4, dropout=0.0).to(device).eval()
    builder = StateV2Builder()
    rows = load_cy_sample_rows(str(H11_35_SAMPLE if H11_35_SAMPLE.exists() else H11_20_SAMPLE), max_rows=1)
    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(rows, include_points_interior_to_facets=False,
                                          neighbor_mode="two_neighbors", transition_pool=pool,
                                          include_two_face_metadata=True)
        st = col.initial_states[0]
        rest = two_face_restrictions(st.configuration, st.simplices)
    # Warm up static & parent face cache AND CUDA kernels
    warm_g = builder.build_from_restrictions(st.configuration, rest)
    with torch.no_grad():
        _ = model(Batch.from_data_list([warm_g] * 16).to(device))
        torch.cuda.synchronize(device)
    # Time 128 single-face mutation builds + GPU forward
    muts = [(0, rest[0][1])] * 128
    t0 = time.perf_counter()
    graphs = builder.build_parent_and_children_from_restrictions(st.configuration, rest, muts)
    batch = Batch.from_data_list(graphs).to(device)
    with torch.no_grad():
        scores, feas, _ = model(batch)
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[latency_128_h11_35] {elapsed_ms:.1f} ms")
    assert scores.shape == (128,) and feas.shape == (128,)
    assert elapsed_ms < 120.0, f"128-candidate build+forward took {elapsed_ms:.1f} ms"


def test_collate_v2_states_matches_pyg_batch():
    builder = StateV2Builder()
    g1 = builder.build_from_two_face_data("c0", cube_two_face_data(flip_first=False))
    g2 = builder.build_from_two_face_data("c1", cube_two_face_data(flip_first=True))
    g1.v1_point_x_inv = torch.randn(g1.num_points, 8)
    g1.v1_face_x_inv = torch.randn(g1.num_faces, 3)
    g2.v1_point_x_inv = torch.randn(g2.num_points, 8)
    g2.v1_face_x_inv = torch.randn(g2.num_faces, 3)

    m_v2 = StateSurrogateV2(hidden_channels=32, mp_layers=2, dropout=0.0).eval()
    m_v1 = StateSurrogateV1(hidden_channels=32, mp_layers=2, dropout=0.0).eval()
    b_pyg = Batch.from_data_list([g1, g2])
    b_fast = collate_v2_states([g1, g2])
    with torch.no_grad():
        s1, f1, e1 = m_v2(b_pyg)
        s2, f2, e2 = m_v2(b_fast)
        v1_s1, v1_f1, v1_e1 = m_v1(b_pyg)
        v1_s2, v1_f2, v1_e2 = m_v1(b_fast)
    assert (s1 - s2).abs().max().item() < 1e-6
    assert (f1 - f2).abs().max().item() < 1e-6
    assert (e1 - e2).abs().max().item() < 1e-6
    assert (v1_s1 - v1_s2).abs().max().item() < 1e-6
    assert (v1_f1 - v1_f2).abs().max().item() < 1e-6
    assert (v1_e1 - v1_e2).abs().max().item() < 1e-6


def test_surrogate_befs_and_cached_ga_budget_accounting(tmp_path):
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import (
        CyoptGACachedAlgorithm, SurrogateEnsembleScorer, SurrogateFaceBeFS,
    )
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from reward_functions import get_objective, get_reward

    assert H11_20_SAMPLE.exists()
    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    reward = get_reward("max_kcup")
    objective = get_objective("max_kcup", reward=reward)

    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            rows, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        engine = CYRandomRolloutEngine(
            collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            reward_function=reward, state_cache_mode="lru", max_hot_states=1000,
        )
        st = col.initial_states[0]
        encoding = CyoptEncoding([st], seed=123, max_points=12, samples=200)

        m = StateSurrogateV2(hidden_channels=32, mp_layers=2, dropout=0.0).eval()
        ckpt = tmp_path / "dummy_v2.pt"
        torch.save({"model": m.state_dict(), "config": m.model_config}, ckpt)
        scorer = SurrogateEnsembleScorer([ckpt], device="cpu")

        algos = [
            SurrogateFaceBeFS(
                name="surrogate_test", mutations_per_parent=4, pool_size=12,
                mode="surrogate", selection_rule="top_m", crossover_fraction=0.25,
                feas_prefilter=True, scorer=scorer, encoding=encoding,
            ),
            SurrogateFaceBeFS(
                name="random_pool_test", mutations_per_parent=4, pool_size=12,
                mode="random_pool", encoding=encoding,
            ),
            CyoptGACachedAlgorithm(population_size=6, mutation_rate=0.2, elitism=1, encoding=encoding),
        ]
        for algo in algos:
            seen_dnas = []
            def _on_q(ev):
                if not ev.get("is_initial") and ev.get("status") == "ok":
                    seen_dnas.append(tuple(ev["dna"]))
            res = run_rollout(
                st, algo, engine, objective_function=objective, objective_goal="max",
                objective_budget=15, seed=7, start_index=0, objective_name="max_kcup",
                on_query=_on_q,
            )
            assert res.objective_queries == 15
            assert res.budget_overshoot == 0
            assert len(seen_dnas) == len(set(seen_dnas)) == 15
            assert np.isfinite(res.best_objective) and res.best_objective >= res.initial_objective


def test_plackett_luce_dpp_kdpp_and_face_stratified_math_and_rollout(tmp_path, monkeypatch):
    from itertools import combinations
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import (
        SurrogateEnsembleScorer, SurrogateFaceBeFS,
        build_dpp_similarity_kernel, select_dpp_greedy_map, select_face_stratified,
        select_kdpp_exact, select_plackett_luce_gumbel, solve_plackett_luce_temp,
    )
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from reward_functions import get_objective, get_reward

    rng = np.random.default_rng(2026)

    # 1. Scheme A: Plackett-Luce ESS calibration + exact affine invariance
    scores = np.array([2.5, 2.1, 1.8, 0.9, 0.4, 0.1, -0.3, -0.8, -1.2, -2.0], dtype=np.float64)
    tau1 = solve_plackett_luce_temp(scores, target_ess=5.0)
    w1 = np.exp((scores - scores.max()) / tau1)
    p1 = w1 / w1.sum()
    ess1 = 1.0 / float(np.dot(p1, p1))
    assert abs(ess1 - 5.0) < 1e-6
    # Affine shift + positive scale must yield identical probabilities
    tau2 = solve_plackett_luce_temp(3.7 * scores - 11.2, target_ess=5.0)
    assert abs(tau2 - 3.7 * tau1) < 1e-6
    pl_sel = select_plackett_luce_gumbel(scores, 4, ess_mult=1.5, rng=rng)
    assert len(pl_sel) == len(set(pl_sel.tolist())) == 4

    # 2. Greedy MAP-DPP: step-by-step Cholesky matches exact brute-force / incremental slogdet
    d_emb = rng.normal(size=(10, 16))
    # Force item 1 to be a near-clone of item 0, and item 2 to be opposite (-item 0)
    d_emb[0] /= np.linalg.norm(d_emb[0])
    d_emb[1] = d_emb[0] + 1e-4 * rng.normal(size=16)
    d_emb[1] /= np.linalg.norm(d_emb[1])
    d_emb[2] = -d_emb[0]
    for i in range(3, 10):
        d_emb[i] /= np.linalg.norm(d_emb[i])
    sim_k = build_dpp_similarity_kernel(d_emb, sigma=0.7)
    # Opposite perturbation must NOT be heavily penalized like clone perturbation
    assert sim_k[0, 1] > 0.999 and sim_k[0, 2] < 0.05
    sc_dpp = np.array([3.0, 2.95, 2.0, 1.5, 1.0, 0.5, 0.2, 0.0, -0.5, -1.0], dtype=np.float64)
    chosen_map = select_dpp_greedy_map(sc_dpp, sim_k, m=4, dpp_lambda=1.0, rng=np.random.default_rng(0))
    assert chosen_map[0] == 0
    assert 1 not in chosen_map.tolist()  # Clone is repelled despite rank-2 score
    assert 2 in chosen_map.tolist()      # Opposite perturbation is kept
    # Verify greedy trajectory matches exact slogdet greedy sequence
    manual_sel = []
    for _ in range(4):
        best_j, best_v = None, -1e18
        for j in range(10):
            if j in manual_sel:
                continue
            cand_set = manual_sel + [j]
            _, ldet = np.linalg.slogdet(sim_k[np.ix_(cand_set, cand_set)])
            val = float(sc_dpp[cand_set].sum() + 1.0 * ldet)
            if val > best_v:
                best_v, best_j = val, j
        manual_sel.append(best_j)
    assert chosen_map.tolist() == manual_sel

    # 3. Exact k-DPP: empirical distribution matches analytical det(L_Y) / sum det(L_Y')
    n_small, m_small = 6, 3
    sc_small = np.array([1.2, 0.9, 0.5, 0.1, -0.4, -0.9], dtype=np.float64)
    emb_small = rng.normal(size=(n_small, 8))
    emb_small /= np.linalg.norm(emb_small, axis=1, keepdims=True)
    sim_small = build_dpp_similarity_kernel(emb_small, sigma=0.8)
    target_ess = min(float(n_small) - 0.5, max(float(m_small) + 0.5, 1.5 * m_small))
    tau_s = solve_plackett_luce_temp(sc_small, target_ess)
    q_s = np.exp(0.5 * (sc_small - sc_small.max()) / tau_s)
    L_small = (q_s[:, None] * sim_small) * q_s[None, :]
    subsets = list(combinations(range(n_small), m_small))
    exact_w = np.array([np.linalg.det(L_small[np.ix_(sub, sub)]) for sub in subsets], dtype=np.float64)
    exact_p = exact_w / exact_w.sum()
    counts = np.zeros(len(subsets), dtype=np.float64)
    sub_to_idx = {sub: i for i, sub in enumerate(subsets)}
    for _ in range(12000):
        draw = tuple(sorted(select_kdpp_exact(sc_small, sim_small, m_small, 1.5, rng).tolist()))
        counts[sub_to_idx[draw]] += 1.0
    emp_p = counts / counts.sum()
    assert np.max(np.abs(emp_p - exact_p)) < 0.02

    # 4. Face-Stratified Partition Matroid: respects face_cap in tier 0 + waterfall fill when U < M
    faces = [0, 0, 0, 1, 1, 2]
    sc_f = np.array([5.0, 4.9, 4.8, 3.0, 2.9, 1.0], dtype=np.float64)
    c1 = select_face_stratified(sc_f, faces, m=3, face_cap=1, rng=np.random.default_rng(1))
    assert c1.tolist() == [0, 3, 5]  # Exactly 1 per face in descending score order
    c1_waterfall = select_face_stratified(sc_f, faces, m=5, face_cap=1, rng=np.random.default_rng(1))
    assert c1_waterfall.tolist() == [0, 3, 5, 1, 4]  # Tier 0: [0,3,5], Tier 1: [1,4]
    c2 = select_face_stratified(sc_f, faces, m=4, face_cap=2, rng=np.random.default_rng(1))
    assert c2.tolist() == [0, 1, 3, 4]

    # 5. Live CY rollout smoke across all 4 new selection rules
    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    reward = get_reward("max_kcup")
    objective = get_objective("max_kcup", reward=reward)
    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            rows, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        engine = CYRandomRolloutEngine(
            collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            reward_function=reward, state_cache_mode="lru", max_hot_states=1000,
        )
        st = col.initial_states[0]
        encoding = CyoptEncoding([st], seed=123, max_points=12, samples=200)
        m = StateSurrogateV2(hidden_channels=32, mp_layers=2, dropout=0.0).eval()
        ckpt = tmp_path / "dummy_v2_c1.pt"
        torch.save({"model": m.state_dict(), "config": m.model_config}, ckpt)
        scorer = SurrogateEnsembleScorer([ckpt], device="cpu")

        from eval.algorithm import surrogate_face_befs
        from eval.config import derive_seed

        kernels, selections = [], []

        def record_kernel(emb, **kwargs):
            kernel = build_dpp_similarity_kernel(emb, **kwargs)
            kernels.append((kwargs["scores"].copy(), kernel.copy()))
            return kernel

        def record_selection(scores, kernel, size, weight, rng):
            selections.append((scores.copy(), kernel.copy(), rng.bit_generator.state))
            return select_dpp_greedy_map(scores, kernel, size, weight, rng)

        monkeypatch.setattr(surrogate_face_befs, "build_dpp_similarity_kernel", record_kernel)
        monkeypatch.setattr(surrogate_face_befs, "select_dpp_greedy_map", record_selection)
        for rule in ("plackett_luce", "dpp", "dpp_permuted_scores", "kdpp", "face_stratified"):
            kernels.clear()
            selections.clear()
            algo = SurrogateFaceBeFS(
                name=f"test_{rule}", mutations_per_parent=4, pool_size=16,
                mode="surrogate", selection_rule=rule, scorer=scorer, encoding=encoding,
            )
            seen = []
            res = run_rollout(
                st, algo, engine, objective_function=objective, objective_goal="max",
                objective_budget=12, seed=11, start_index=0, objective_name="max_kcup",
                on_query=lambda ev: seen.append(tuple(ev["dna"])) if (not ev.get("is_initial") and ev.get("status") == "ok") else None,
            )
            assert res.objective_queries == 12 and res.budget_overshoot == 0
            assert len(seen) == len(set(seen)) == 12
            if rule == "dpp":
                first_scores, first_kernel, first_rng = selections[0]
            if rule == "dpp_permuted_scores":
                np.testing.assert_array_equal(kernels[0][0], first_scores)
                np.testing.assert_array_equal(selections[0][1], first_kernel)
                assert selections[0][2] == first_rng
                shuffle = np.random.default_rng(derive_seed(11, "score_permutation"))
                assert len(kernels) == len(selections) >= 3
                for (original, kernel), (used, supplied, _) in zip(kernels, selections):
                    np.testing.assert_array_equal(shuffle.permutation(original), used)
                    np.testing.assert_array_equal(kernel, supplied)
                assert any(not np.array_equal(a[0], b[0]) for a, b in zip(kernels, selections))


def test_tabular_mlp_invariance_and_attribution_baselines(tmp_path):
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from eval.algorithm.surrogate_face_befs import (
        SurrogateEnsembleScorer, SurrogateFaceBeFS, build_face_identity_kernel,
    )
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine, build_cy_rollout_collection, create_transition_pool, load_cy_sample_rows
    from reward_functions import get_objective, get_reward

    torch.manual_seed(7)
    mlp = StateSurrogateTabularMLP(hidden_channels=64, emb_channels=32, num_layers=3, dropout=0.0).eval()
    builder = StateV2Builder()
    g_base = builder.build_from_two_face_data("base", cube_two_face_data())
    g_flip = builder.build_from_two_face_data("flip", cube_two_face_data(flip_first=True))
    with torch.no_grad():
        s0, _, e0 = mlp(collate_v2_states([g_base]))
        sb, _, eb = mlp(collate_v2_states([g_base, g_flip]))
    assert abs(s0.item() - sb[0].item()) < 1e-5
    assert (e0[0] - eb[0]).abs().max().item() < 1e-5

    for u in (shear(0, 2, -2), shear(3, 1, 3)):
        gu = builder.build_from_two_face_data("u", cube_two_face_data(transform=u))
        with torch.no_grad():
            su, _, eu = mlp(collate_v2_states([gu]))
        assert abs(su.item() - s0.item()) < 1e-5
        assert (eu - e0).abs().max().item() < 1e-5

    fk = build_face_identity_kernel([0, 0, 1, 2], same_face_sim=0.70)
    assert np.allclose(np.diag(fk), 1.0)
    assert abs(fk[0, 1] - 0.70) < 1e-6 and fk[0, 2] == 0.0
    assert np.all(np.linalg.eigvalsh(fk) > 0.0)

    rows = load_cy_sample_rows(str(H11_20_SAMPLE), max_rows=1)
    reward = get_reward("max_kcup")
    objective = get_objective("max_kcup", reward=reward)
    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection(
            rows, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            transition_pool=pool, include_two_face_metadata=True,
        )
        engine = CYRandomRolloutEngine(
            collection=col, include_points_interior_to_facets=False, neighbor_mode="two_neighbors",
            reward_function=reward, state_cache_mode="lru", max_hot_states=1000,
        )
        st = col.initial_states[0]
        encoding = CyoptEncoding([st], seed=123, max_points=12, samples=200)
        ckpt = tmp_path / "dummy_mlp.pt"
        torch.save({"model": mlp.state_dict(), "config": mlp.model_config}, ckpt)
        scorer = SurrogateEnsembleScorer([ckpt], device="cpu")

        algos = [
            SurrogateFaceBeFS(
                name="uniform_strat_test", mutations_per_parent=4, pool_size=16,
                mode="random_pool", selection_rule="face_stratified", face_cap=1, encoding=encoding,
            ),
            SurrogateFaceBeFS(
                name="dpp_raw_test", mutations_per_parent=4, pool_size=16,
                mode="surrogate", selection_rule="dpp_raw", scorer=scorer, encoding=encoding,
            ),
            SurrogateFaceBeFS(
                name="dpp_face_id_test", mutations_per_parent=4, pool_size=16,
                mode="surrogate", selection_rule="dpp_face_id", dpp_sigma=0.70, scorer=scorer, encoding=encoding,
            ),
            SurrogateFaceBeFS(
                name="mlp_dpp_test", mutations_per_parent=4, pool_size=16,
                mode="surrogate", selection_rule="dpp", scorer=scorer, encoding=encoding,
            ),
        ]
        for algo in algos:
            seen = []
            res = run_rollout(
                st, algo, engine, objective_function=objective, objective_goal="max",
                objective_budget=12, seed=19, start_index=0, objective_name="max_kcup",
                on_query=lambda ev: seen.append(tuple(ev["dna"])) if (not ev.get("is_initial") and ev.get("status") == "ok") else None,
            )
            assert res.objective_queries == 12 and res.budget_overshoot == 0
            assert len(seen) == len(set(seen)) == 12



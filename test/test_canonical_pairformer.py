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

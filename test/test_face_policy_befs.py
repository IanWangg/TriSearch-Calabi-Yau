"""Face proposals, the global frontier, and credit across BeFS expansions."""

from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from core.cy_checkpointing import save_policy_checkpoint
from core.train_face_policy_befs import update_policy
from eval.algorithm.face_mutation import FaceDecision, FaceMutationBeFS, POLICY_BEFS, UNIFORM_BEFS, draw_mutations
from models.face_selection_policy import FaceSelectionPolicy
from test_cy_two_face_data import square_state


def test_policy_changes_face_frequency_and_keeps_frt_uniform():
    rng = np.random.default_rng(13)
    parent = (1, 2)
    bounds = ((0, 4), (0, 4))
    counts = np.zeros((2, 5), dtype=int)
    for _ in range(6000):
        (child,), _, _ = draw_mutations(parent, bounds, {parent}, 1, rng, np.log([0.8, 0.2]))
        (face,) = [p for p in range(2) if child[p] != parent[p]]
        counts[face, child[face]] += 1
    assert counts[0].sum() / counts.sum() == pytest.approx(0.8, abs=0.025)
    for face in range(2):
        assert counts[face, parent[face]] == 0
        np.testing.assert_allclose(np.delete(counts[face], parent[face]) / counts[face].sum(), 0.25, atol=0.045)

    # The first face is certain under these logits but has already been exhausted.
    children, draws, fallback = draw_mutations((0, 0), ((0, 1), (0, 1)), {(0, 0), (1, 0)},
                                               1, rng, np.array([0., -1000.]))
    assert children == [(0, 1)] and draws.tolist() == [50, 0]
    assert len(fallback) == 1 and fallback[0][0] == 1


@pytest.mark.parametrize("name", [UNIFORM_BEFS, POLICY_BEFS])
@pytest.mark.parametrize("budget", [4, 10])
def test_face_befs_keeps_siblings_and_charges_only_feasible_new_dna(name, budget):
    start = (0, 0, 0)
    values = {start: 8, (1, 0, 0): 10, (0, 1, 0): 9, (0, 0, 1): 5,
              (1, 1, 0): 1, (1, 0, 1): 2, (0, 1, 1): 20}
    labels = [(1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 6)]
    configuration = SimpleNamespace(two_face_labels=labels)
    initial = SimpleNamespace(key=start, configuration=configuration)
    context = SimpleNamespace(initial=SimpleNamespace(state=initial, objective=8), remaining_budget=budget,
                              best_objective=8, goal="max", seed=123)
    parents, queries, rejected, decisions = [], [], [], []

    @contextmanager
    def generation(_, **metadata):
        parents.append(tuple(metadata["parent_dna"]))
        yield

    def evaluate(state, *, dna):
        assert dna not in queries and context.remaining_budget > 0
        queries.append(dna)
        context.remaining_budget -= 1
        context.best_objective = max(context.best_objective, values[dna])
        return values[dna]

    def logits(_, faces):
        assert faces == [3, 1, 0]  # codebook order differs from encoder order, including one fixed face
        return np.zeros(3)

    context.generation = generation
    context.materialize_candidate = lambda _, dna: SimpleNamespace(key=dna) if dna in values else None
    context.evaluate_candidate = evaluate
    context.reject = lambda dna, _: rejected.append(dna)
    polytope = SimpleNamespace(faces=lambda _: [SimpleNamespace(labels=f) for f in reversed(labels)])
    encoding = SimpleNamespace(bounds=((0, 1),) * 3, initial_dna={start: start}, polytope=polytope,
                               metadata={"face_triangulations": [[0, 1], [0], [0, 1], [0, 1]]})
    model = SimpleNamespace(position_logits=logits) if name == POLICY_BEFS else None
    search = FaceMutationBeFS(name, 3, encoding, model, decisions if model else None)
    reason = search.run_population(context)
    if budget == 4:
        assert reason == "budget_exhausted" and len(queries) == 4
        assert parents == [start, (1, 0, 0)]
    else:
        assert reason == "frontier_exhausted" and len(queries) == 6
        assert parents == [start, (1, 0, 0), (0, 1, 0), (0, 1, 1)]
        assert rejected == [(1, 1, 1)] and context.best_objective == 20
        if model:
            assert [d.best_before for d in decisions] == [8, 10, 10, 20]


def test_delayed_search_return_updates_face_probabilities_and_reloads(tmp_path):
    torch.manual_seed(42)
    state = square_state(dimension=4)
    model = FaceSelectionPolicy(hidden_channels=8, num_layers=1)
    faces = [1, 0]
    np.testing.assert_array_equal(model.position_logits(state, faces), [0, 0])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # Only a later expansion raises the global best. Earlier choices still get credit.
    decisions = [FaceDecision(state, faces, np.array(counts), [], 1.) for counts in ([3, 1], [1, 1])]
    assert update_policy(model, optimizer, decisions, 4.) > 0
    logits = model.position_logits(state, faces)
    assert logits[0] > logits[1]
    save_policy_checkpoint(model, str(tmp_path / "latest.pth"))
    loaded, _ = FaceSelectionPolicy.load(tmp_path, "cpu")
    np.testing.assert_array_equal(loaded.position_logits(state, faces), logits)


def test_parallel_forward_and_gradient_match_single_episode():
    import copy
    from core.train_parallel_face_befs import update_batch

    torch.manual_seed(12)
    state = square_state(dimension=4)
    model = FaceSelectionPolicy(hidden_channels=8, num_layers=1)
    other = copy.deepcopy(model)
    first, second = [1, 0], [0]
    scores, values = model.forward_states([state, state], [first, second])
    for i, subset in enumerate([first, second]):
        expected, value = model(state, subset)
        torch.testing.assert_close(scores[i], expected)
        torch.testing.assert_close(values[i], value)
    decisions = [FaceDecision(state, first, np.array([3, 1]), [], 1.),
                 FaceDecision(state, second, np.array([2]), [], 2.)]
    update_policy(model, torch.optim.SGD(model.parameters(), lr=0.01), decisions, 4.)
    episode = ({"best_objective": 4.}, decisions)
    update_batch(other, torch.optim.SGD(other.parameters(), lr=0.01), [episode, episode])
    for actual, expected in zip(other.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_paired_eval_entrypoint_uses_checkpoint_and_shared_frst(tmp_path):
    pytest.importorskip("cyopt")
    from eval.config import EvaluationSpec
    from eval.pipeline import run_evaluation
    from eval.results.plotting import read_comparison
    from eval.setup import EvaluationSetup, save_eval_setup

    weights = tmp_path / "face_policy" / "latest.pth"
    save_policy_checkpoint(FaceSelectionPolicy(hidden_channels=8, num_layers=1), str(weights))
    fixture = Path(__file__).resolve().parents[1] / "data/cy/two_neighbors_h11_12.samples.jsonl"
    row = json.loads(fixture.read_text().splitlines()[0])
    spec = EvaluationSpec(1, 12, 1, 4, algorithms=(UNIFORM_BEFS, POLICY_BEFS),
                          mutations_per_parent=2, face_policy_checkpoint=str(weights), force_cpu=True)
    setup = EvaluationSetup([row], {"parameters": spec.setup_parameters()})
    save_eval_setup(setup, tmp_path / "setup")
    run = run_evaluation(spec, setup, output_dir=tmp_path / "paired")
    baseline, learned = run.rollouts
    assert baseline.initial_state_key == learned.initial_state_key
    assert baseline.initial_objective == learned.initial_objective
    assert baseline.objective_queries == learned.objective_queries == 4
    assert baseline.transition_count == learned.transition_count == 0
    assert read_comparison(run.output_dir).setup_id == setup.setup_id

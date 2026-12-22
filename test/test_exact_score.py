"""Exact Score query semantics on controlled pools."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("goal,expected,parent", [("max",[2,3,1],(2,0)), ("min",[4,0,3],(0,2))])
def test_exact_score_pool_order_and_budget(monkeypatch, goal, expected, parent):
    from eval.algorithm import surrogate_face_befs as search
    labels = [(0,1,2),(3,4,5)]
    state = SimpleNamespace(key="root",configuration=SimpleNamespace(two_face_labels=labels),simplices=labels)
    encoding = SimpleNamespace(
        metadata={"face_triangulations":[[[lab]]*4 for lab in labels]},
        bounds=[(0,3)]*2, initial_dna={"root":(0,0)},
        polytope=SimpleNamespace(faces=lambda dim:[SimpleNamespace(labels=lab) for lab in labels]),
    )
    first = [(1,0),(0,3),(3,0),(2,0),(0,1),(0,2)]
    # Infeasible (0,3) must not count. The final pool stops after its first query.
    def draw(dna, bounds, known, count, rng):
        if dna == (0,0):
            batch = first
        else:
            assert dna == parent and set(first).issubset(known)
            batch = [(2,1),(2,2)] if goal == "max" else [(1,2),(2,2)]
        return [(i,x[i],x) for x in batch for i in range(2) if x[i]!=dna[i]]
    monkeypatch.setattr(search, "_draw_uniform_single_face_pool", draw)
    measured = []
    @contextmanager
    def generation(*args, **kwargs):
        yield
    def evaluate(st, *, dna):
        measured.append(dna)
        ctx.remaining_budget -= 1
        return [3,5,7,4,1,2][len(measured)-1]
    ctx = SimpleNamespace(seed=12,goal=goal,initial=SimpleNamespace(state=state,objective=4),
                          remaining_budget=6,generation=generation,reject=lambda *a:None,
                          materialize_candidate=lambda enc,x: None if x==(0,3) else state,
                          evaluate_candidate=evaluate)
    algo=search.SurrogateFaceBeFS(mode="exact_score",selection_rule="face_stratified",
                                  pool_size=6,mutations_per_parent=3,encoding=encoding)
    assert algo.run_population(ctx) == "budget_exhausted"
    assert measured[:5] == [x for x in first if x != (0,3)]
    assert len(measured) == len(set(measured)) == 6
    log = [x for x in algo.candidate_log if x["feasible"]]
    assert [i for _,i in sorted((x["rank"],i) for i,x in enumerate(log[:5]) if x["rank"] is not None)] == expected
    assert log[-1]["rank"] == 0


@pytest.mark.parametrize("mori", [False, True])
def test_exact_trace_replay(mori):
    """Ties, negative log utilities and a budget that cuts through a pool."""
    from eval.sweep.exact_score_20261221.scripts.check import check_search

    # One face, with 24 tied pairs. Either member of the winning pair
    # can be the first parent, but its admission order must be respected.
    sign = 1 if mori else -1
    costs = [60] + [50 - (q - 1) // 2 for q in range(1, 49)] + [32, 20]
    rows = [dict(query=q, version=1, objective=sign * v,
                 dna=[q, 0] if q <= 48 else [47, q - 48]) for q, v in enumerate(costs)]
    retained = [q for high in range(48, 32, -2) for q in (high-1, high)]
    edges = [
        dict(parent_dna=[0, 0], before=0, feasible=48, proposals=52, evaluated=48,
             retained_queries=retained),
        dict(parent_dna=[47, 0], before=48, feasible=40, proposals=45, evaluated=2,
             retained_queries=[50, 49]),
    ]
    run = dict(objective_queries=50, budget_overshoot=0, termination_reason="budget_exhausted",
               init_raw=60*sign, best_raw=20*sign, init_utility=-60, best_utility=-20,
               curve_utility={"0": -60, "50": -20}, curve_raw={"0": 60*sign, "50": 20*sign},
               expansions=2, exact_expansions=edges)
    check_search(run, rows, budget=50, minimize=mori)
    with pytest.raises(AssertionError):
        check_search(run, rows, budget=50, minimize=not mori)
    edges[1]["parent_dna"] = [48, 0]
    with pytest.raises(AssertionError):
        check_search(run, rows, budget=50, minimize=mori)
    edges[1]["parent_dna"] = [47, 0]
    edges[1]["evaluated"] = 3
    with pytest.raises(AssertionError):
        check_search(run, rows, budget=50, minimize=mori)

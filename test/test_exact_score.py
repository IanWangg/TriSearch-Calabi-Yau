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

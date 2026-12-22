"""Check the h=30 Face Quota or Exact Score incumbents with the original direct ray-count LP."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from functools import partial
import hashlib
import json
import multiprocessing
import os

from collect_results import ROOT, write
from eval.config import derive_seed

OUT = ROOT/"results/supplement"


def check(row, method="quota"):
    import cpu_pyg  # noqa: F401
    from core.cytools_config import configure_cytools
    from eval.algorithm.cyopt_ga import CyoptEncoding
    from mdp.cy_geometry_worker import _triangulate
    from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool
    from mdp.cy_state_record import canonical_simplices
    from reward_functions.min_mori_cap import mori_cap_target
    configure_cytools(worker=True)
    results=[]
    study = ROOT if method == "quota" else ROOT.parent/"exact_score_20261221"
    p=row["polytope_index"]
    with create_transition_pool(num_workers=1) as pool:
        col=build_cy_rollout_collection([row],include_points_interior_to_facets=False,
                  neighbor_mode="two_neighbors",transition_pool=pool,include_two_face_metadata=True)
        enc=CyoptEncoding(col.initial_states,seed=derive_seed(0,"cyopt_encoding",p),max_points=12,samples=1000)
        memo={}
        for i,st in enumerate(col.initial_states):
            trace=study/f"results/mori_h30/queries/{method}_r0/p{p}_s{i}.jsonl"
            rows=list(map(json.loads,trace.open()))
            for q in (100,500):
                winner=min(rows[:q+1],key=lambda r:r["objective"])
                key=winner["state_sha256"]
                if key not in memo:
                    state=enc.decode(tuple(winner["dna"]),st)
                    assert hashlib.sha256(state.key.encode()).hexdigest()==key
                    cy=_triangulate(enc.polytope,state.configuration,canonical_simplices(state.simplices)).get_cy()
                    memo[key]=int(mori_cap_target(cy,backend="mosek"))
                results.append(dict(h=30,polytope_index=p,start_index=i,checkpoint=q,query=winner["query"],
                                    state_sha256=key,recorded=winner["objective"],direct=memo[key]))
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("quota", "exact_score"), default="quota")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ["CY_MORI_DIRECT_LP"]="1"
    starts=[r for r in map(json.loads,(OUT/"starts.jsonl").open()) if r["h11"]==30][:10]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as jobs:
        results=[r for rows in jobs.map(partial(check, method=args.method),starts) for r in rows]
    assert len(results)==40 and all(r["recorded"]==r["direct"] for r in results)
    name = "mori_direct.csv" if args.method == "quota" else "mori_exact_direct.csv"
    write(OUT/name, results)
    print("Verified",len(results),"Mori checkpoints on",len({r["state_sha256"] for r in results}),"states")

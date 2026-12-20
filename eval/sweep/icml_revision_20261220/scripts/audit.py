"""Reconstruct candidate FRSTs, replay the original solver, then certify the minimum exactly."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings

import numpy as np
from certificate import exact_certificate, verify
from core.cytools_config import configure_cytools
from eval.algorithm.cyopt_ga import CyoptEncoding
from eval.config import derive_seed
from mdp.cy_geometry_worker import _triangulate
from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool
from mdp.cy_state_record import canonical_simplices, two_face_restrictions
from reward_functions.max_kcup import MaxKcupReward

ROOT = Path(__file__).resolve().parents[1]


def certify(cy, key, measured):
    cone = cy.mori_cone_cap(in_basis=True)
    raw = np.asarray(cone.rays())
    rows = raw.astype(np.int64)
    assert np.array_equal(rows,raw)
    assert np.array_equal(cone.dual().hyperplanes(),rows)
    # Observe the ordinary reward provider's final iterate without altering it.
    tips=[]
    def volume(tip):
        tips.append(tip.copy())
        return cy.compute_cy_volume(tip)
    proxy = SimpleNamespace(dimension=cy.dimension, mori_cone_cap=lambda in_basis:cone,
                            compute_cy_volume=volume)
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        original = MaxKcupReward().metric(SimpleNamespace(key=key, cy_triangulation=SimpleNamespace(get_cy=lambda:proxy)))
    rescaled = any('retrying with rescaled' in str(m.message) for m in messages)
    assert len(tips)==1
    assert not any('retrying with osqp' in str(m.message) or 'retrying with cvxopt' in str(m.message) for m in messages)
    approximate = tips[0]
    residual = max(0.,1.-float((rows @ approximate).min()))
    # Use lexicographic order to decouple certificate indices from decoder iteration order.
    rows = rows[np.lexsort(rows.T[::-1])]
    triples=[]
    for idx,v in cy.intersection_numbers(in_basis=True, format='dok').items():
        assert float(v)==int(v)
        triples.append([*map(int,idx),int(v)])
    cert=exact_certificate(rows, approximate)
    exact_vol=verify(rows,triples,cert)
    return rows,dict(approximate_tip=approximate.tolist(),original_log_volume=math.log(measured),
                     replay_log_volume=math.log(original), violation=residual,replay_retry=rescaled,
                     kappa=triples,certificate=cert,exact_volume=str(exact_vol),
                     exact_log_volume=math.log(exact_vol),rows=len(rows),
                     rows_sha256=hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest())


def run(task):
    row,cases,out=task
    configure_cytools(worker=True)
    h,p=row['h11'],row['polytope_index']
    with create_transition_pool(num_workers=1) as pool:
        col = build_cy_rollout_collection([row],include_points_interior_to_facets=False,
                  neighbor_mode='two_neighbors',transition_pool=pool,include_two_face_metadata=True)
        starts=col.initial_states
        assert len(starts)==2
        enc=CyoptEncoding(starts,seed=derive_seed(0,'cyopt_encoding',p),max_points=12,samples=1000)
        for c in cases:
            key=c['state_sha256']
            path=out/f'{key}.json'
            if path.exists():
                continue
            state=enc.decode(tuple(c['dna']),starts[c['start_index']])
            assert state is not None and hashlib.sha256(state.key.encode()).hexdigest()==key
            simp=canonical_simplices(state.simplices)
            t=_triangulate(enc.polytope,state.configuration,simp)
            assert tuple(enc.polytope.triang_to_dna(t))==tuple(c['dna'])
            rows,proof=certify(t.get_cy(),key,c['objective'])
            assert c['retry']==proof['replay_retry'],c
            proof.update(h=h,polytope_index=p,state_sha256=key,dna=c['dna'],simplices=simp,
                         codebook_sha256=enc.metadata['codebook_sha256'],
                         restrictions=two_face_restrictions(state.configuration,simp))
            small=rows.astype('<i2')
            assert np.array_equal(small,rows)
            np.savez_compressed(path.with_suffix('.npz'), rows=small)
            path.with_suffix('.tmp').write_text(json.dumps(proof)+'\n')
            path.with_suffix('.tmp').replace(path)
            print(h,p,c['arm'],key[:8],proof['violation'],proof['exact_log_volume']-proof['original_log_volume'],flush=True)
    return p


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--folder',type=Path,default=ROOT/'results/certificates')
    parser.add_argument('--starts',type=Path,default=ROOT/'results/supplement/starts.jsonl')
    args=parser.parse_args()
    by_poly=defaultdict(list)
    with (args.folder/'cases.jsonl').open() as f:
        for c in map(json.loads,f):
            if not (args.folder/f"{c['state_sha256']}.json").exists():
                by_poly[c['h'],c['polytope_index']].append(c)
    rows={(r['h11'],r['polytope_index']):r for r in map(json.loads,args.starts.open())}
    tasks=[(rows[k],v,args.folder) for k,v in sorted(by_poly.items(),key=lambda item:-len(item[1]))]
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        list(pool.map(run,tasks))


if __name__=='__main__':
    main()

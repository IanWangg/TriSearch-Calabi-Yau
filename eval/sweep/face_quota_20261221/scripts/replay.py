"""Frozen CYJump scoring and search. Run from the unpacked directory."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from contextlib import contextmanager

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np
if os.environ.get('CPU_ONLY_PYG')=='1':
    import cpu_pyg
from eval.config import derive_seed
from eval.algorithm.surrogate_face_befs import (SurrogateEnsembleScorer, SurrogateFaceBeFS,
    select_face_stratified, _draw_uniform_single_face_pool)
from mdp.cy_state_record import CYPointConfiguration, two_face_restrictions

TASKS = ('volume','axion','mori')


def load(task):
    cfg=json.loads((BASE/'config.json').read_text())
    files=[]
    for item in cfg['ensembles'][task]['members']:
        path=BASE/item['checkpoint']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError(f'Bad checksum for {path.name}')
        files.append(path)
    return cfg, SurrogateEnsembleScorer(files, device='cpu')


def immutable(obj):
    return tuple(map(immutable,obj)) if isinstance(obj,list) else obj


def score(task,path):
    cfg,scorer=load(task)
    data=json.loads(path.read_text())
    config=CYPointConfiguration(**{k:immutable(v) for k,v in data['configuration'].items()})
    edits=[(item['face'],immutable(item['triangles'])) for item in data['candidates']]
    s,_,_=scorer.score_single_face_mutations(config,immutable(data['parent']),edits)
    ids=np.flatnonzero([item['feasible'] for item in data['candidates']])
    if not len(ids):
        raise ValueError('Pool must contain at least one feasible edit')
    params=cfg['search']
    faces=[edits[i][0] for i in ids]
    rng=np.random.default_rng()
    rng.bit_generator.state=data['rng_state']
    chosen=select_face_stratified(s[ids],faces,params['mutations_per_parent'],params['face_cap'],rng)
    return dict(task=task,feasible=ids.tolist(),scores=s.tolist(),selection=ids[chosen].tolist())


@contextmanager
def setup(h,p):
    from core.cytools_config import configure_cytools
    from mdp.cy_rollout import build_cy_rollout_collection, create_transition_pool
    from eval.algorithm.cyopt_ga import CyoptEncoding
    row=next((r for r in map(json.loads,(BASE/'starts.jsonl').open()) if r['h11']==h and r['polytope_index']==p),None)
    if row is None:
        raise ValueError('Unknown test instance. See instances.csv.')
    configure_cytools(worker=True)
    with create_transition_pool(num_workers=1) as pool:
        col=build_cy_rollout_collection([row],include_points_interior_to_facets=False,
                  neighbor_mode='two_neighbors',transition_pool=pool,include_two_face_metadata=True)
        cfg=json.loads((BASE/'config.json').read_text())
        seed=derive_seed(cfg['face_seed'],'cyopt_encoding',p)
        enc=CyoptEncoding(col.initial_states,seed=seed,max_points=cfg['max_points'],samples=cfg['samples'])
        target=next(r for r in csv.DictReader((BASE/'instances.csv').open())
                    if int(r['h'])==h and int(r['polytope_index'])==p)
        if enc.metadata['codebook_sha256']!=target['reconstructed_codebook_sha256']:
            raise ValueError('Unexpected face list. Check pinned CYTools and CYOpt versions.')
        yield col,pool,enc


def recorded_seed(task, method, h, p, i, replicate):
    if replicate == 0 and method != 'exact_score':
        table, field = 'per_start.csv', 'seed'
    elif replicate == 0 and method == 'exact_score' and task in ('axion', 'mori'):
        table, field = 'exact_runs.csv', 'seed'
    elif task == 'volume' and h > 30 and method in ('exact_score', 'quota'):
        table, field = 'volume_repeats.csv', 'rollout_seed'
    else:
        raise ValueError("No such search seed in this experiment")
    with (BASE/table).open() as stream:
        for r in csv.DictReader(stream):
            if (r.get('task', 'volume') == task and r['method'] == method and
                    int(r.get('replicate', 0)) == replicate and int(r['h']) == h and
                    int(r['polytope_index']) == p and int(r['start_index']) == i):
                return int(r[field])
    raise ValueError("No matching experiment. See per_start.csv or volume_repeats.csv.")


def pool_example(task,h,p,i,seed):
    with setup(h,p) as (col,_,enc):
        state=col.initial_states[i]
        parent=two_face_restrictions(state.configuration,state.simplices)
        faces={labels:j for j,(labels,_) in enumerate(parent)}
        books=enc.metadata['face_triangulations']
        mutable=[j for j,rows in enumerate(books) if len(rows)>1]
        index=[faces[tuple(sorted(map(int,f.labels)))] for f in enc.polytope.faces(2)]
        dna=tuple(enc.initial_dna[state.key])
        rng=np.random.default_rng(recorded_seed(task,'quota',h,p,i,seed))
        count=json.loads((BASE/'config.json').read_text())['search']['pool_size']
        draws=_draw_uniform_single_face_pool(dna,enc.bounds,{dna},count,rng)
        candidates=[]
        for pos,val,child in draws:
            j=mutable[pos]
            candidates.append(dict(face=index[j],triangles=books[j][val],dna=child,
                                   feasible=enc.decode(child,state) is not None))
        return dict(h=h,polytope_index=p,start_index=i,search_seed=seed,
                    configuration=asdict(state.configuration),parent=parent,
                    candidates=candidates,rng_state=rng.bit_generator.state)


def search(args):
    from eval.rollout import run_rollout
    from mdp.cy_rollout import CYRandomRolloutEngine
    from reward_functions import get_reward, get_objective, infer_goal
    from eval.algorithm.face_mutation import FaceMutationBeFS
    seed=recorded_seed(args.task,args.method,args.h,args.poly,args.start,args.seed)
    if args.method=='quota':
        cfg,scorer=load(args.task)
    else:
        cfg,scorer=json.loads((BASE/'config.json').read_text()),None
    task=cfg['ensembles'][args.task]
    name=task['objective']
    kw={'mori_cap_backend':'mosek'} if args.task=='mori' else {}
    reward=get_reward(name, **kw)
    objective=get_objective(name,reward=reward)
    params=dict(cfg['search'])
    if args.budget is None:
        args.budget=task['budget']
    if not 0 < args.budget <= task['budget']:
        raise ValueError("Budget must be positive and within the recorded limit")
    def utility(value):
        return math.log(value) if args.task=='volume' else (-value if args.task=='mori' else value)
    with setup(args.h,args.poly) as (col,pool,enc):
        engine=CYRandomRolloutEngine(collection=col,include_points_interior_to_facets=False,
            neighbor_mode='two_neighbors',reward_function=reward,state_cache_mode='lru',
            max_hot_states=2000,transition_pool=pool)
        if args.method=='uniform':
            algo=FaceMutationBeFS(encoding=enc,mutations_per_parent=params['mutations_per_parent'])
        else:
            mode='exact_score' if args.method=='exact_score' else 'surrogate'
            algo=SurrogateFaceBeFS(name=args.method,mode=mode,scorer=scorer,encoding=enc,**params)
        st=col.initial_states[args.start]
        seen=set()
        curve={}
        best=None
        winning_dna=None

        def record(ev):
            nonlocal best,winning_dna
            if ev['status']!='ok':
                raise RuntimeError(ev['error'])
            dna=tuple(ev.get('dna',enc.initial_dna[st.key]))
            if dna in seen:
                raise ValueError('Repeated tuple')
            seen.add(dna)
            u=utility(ev['objective'])
            if best is None or u>best:
                best,winning_dna=u,dna
            if ev['query_index'] in {0,50,100,250,500,1000,args.budget}:
                curve[ev['query_index']]=best

        result=run_rollout(st,algo,engine,objective_function=objective,objective_goal=infer_goal(name),
            batch_objective_function=lambda states:engine.objective_values(states,name),
            objective_budget=args.budget,seed=seed,start_index=args.start,objective_name=name,on_query=record)
        if result.objective_queries!=args.budget or result.budget_overshoot or len(seen)!=args.budget+1:
            raise RuntimeError(result.termination_reason)
        return dict(task=args.task,method=args.method,h=args.h,polytope_index=args.poly,start=args.start,
                    rollout_seed=seed,queries=result.objective_queries,curve=curve,winning_dna=winning_dna,
                    codebook_sha256=enc.metadata['codebook_sha256'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['score','check','search','pool'])
    parser.add_argument('--task',choices=TASKS,default='volume')
    parser.add_argument('--method',choices=['quota','uniform','exact_score'],default='quota')
    parser.add_argument('--input',type=Path,default=BASE/'pool.json')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--h',type=int,default=35)
    parser.add_argument('--poly',type=int,default=0)
    parser.add_argument('--start',type=int,choices=(0,1),default=0)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--budget',type=int)
    args=parser.parse_args()
    if args.command=='check':
        reference=json.loads((BASE/'reference.json').read_text())
        for name in TASKS:
            output=score(name,BASE/'pool.json')
            np.testing.assert_allclose(output['scores'],reference[name]['scores'],rtol=2e-4,atol=2e-4)
            for k in ('selection','feasible'):
                np.testing.assert_array_equal(output[k],reference[name][k])
            print(name,'verified',len(output['scores']),'scores and',len(output['selection']),'selections')
        return
    if args.command=='score':
        result=score(args.task,args.input)
    else:
        # The managed workers also import these bundled modules.
        os.environ['PYTHONPATH']=str(BASE)+os.pathsep+os.environ.get('PYTHONPATH','')
        if args.command=='pool':
            result=pool_example(args.task,args.h,args.poly,args.start,args.seed)
        else:
            result=search(args)
    if args.output:
        args.output.write_text(json.dumps(result)+'\n')
    else:
        print(json.dumps(result))


if __name__=='__main__':
    main()

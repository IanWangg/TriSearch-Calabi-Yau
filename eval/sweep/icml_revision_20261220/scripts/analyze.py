"""Aggregate both searches within a start, then both starts within a polytope."""
from pathlib import Path
import argparse
import csv
import itertools
import json
import sys
import math
import numpy as np
from eval.config import derive_seed
study=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(study.parent/'icml_controls_20261216/scripts'))
from paired_search import paired_stats

H=(35,50)
ARMS=('dpp','permuted','random','quota','local')
COMPARISONS=(('quota','local'),('dpp','quota'),('dpp','local'),('dpp','random'),('dpp','permuted'),
             ('quota','random'),('local','random'),('permuted','random'))
def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def main(out):
    out.mkdir(exist_ok=True,parents=True)
    records={}
    old={'dpp':'dpp','permuted_scores':'permuted','random_pool':'random'}
    existing=list(csv.DictReader((study/'results/supplement/per_start.csv').open()))
    for r in existing:
        if r['task']=='volume' and r['h']=='35' and r['method'] in old:
            key=35,int(r['polytope_index']),int(r['start_index']),old[r['method']],0
            records[key]=(int(r['seed']),{k[2:]:float(v) for k,v in r.items() if k.startswith('u_')},'archive')
    for h in H:
        raw=study/f'results/h{h}/rollouts.jsonl'
        for r in map(json.loads,raw.open()):
            method,seed=r['algorithm'].split('_r')
            key=h,r['polytope_index'],r['start_index'],method,int(seed)
            assert key not in records
            assert r['termination_reason']=='budget_exhausted' and r['budget_overshoot']==0
            records[key]=r['seed'],r['curve'],'replay' if h==50 and seed=='0' and method in old.values() else 'new'
    points=[(35,p) for p in range(20)]+[(50,p) for p in range(225,235)]
    rows=[]
    assert len(records)==600
    for (h,p),i,a,j in itertools.product(points,range(2),ARMS,range(2)):
        seed,curve,source=records[h,p,i,a,j]
        name='face_mutation_befs_randomK' if a=='random' else 'r2_dpp_map'
        assert seed==derive_seed(j,'rollout',name,p,i)
        values=[curve[str(b)] for b in (0,50,100,250,500,1000)]
        assert np.isfinite(values).all() and values==sorted(values)
        assert values[0]==records[h,p,i,'dpp',0][1]['0']
        rows.append(dict(h=h,polytope_index=p,start_index=i,method=a,replicate=j,
                         rollout_seed=seed,shuffle_seed=derive_seed(seed,'score_permutation') if a=='permuted' else '',
                         origin=source,**{f'u_{k}':v for k,v in curve.items()}))
    save(out/'volume_repeats.csv',rows)
    for q in ['100','1000']:
        for a in ARMS:
            values=np.array([[records[h,p,i,a,j][1][q] for h,p in points for i in (0,1)] for j in (0,1)])
            print(q,a,np.round(values.mean(axis=1),4),'mean',round(values.mean(),4))
    paired=[]
    for hset,repl in itertools.product(('pooled','35','50'),('both','0','1')):
        pts=[(h,p) for h,p in points if hset=='pooled' or h==int(hset)]
        js=(0,1) if repl=='both' else (int(repl),)
        for q in ['100','500','1000']:
            def values(a):
                return np.asarray([np.mean([records[h,p,i,a,j][1][q] for i in range(2) for j in js]) for h,p in pts])
            for x,y in COMPARISONS:
                left,right=values(x),values(y)
                res=paired_stats(left-right)
                paired.append(dict(h=hset,replicate=repl,queries=q,left=x,right=y,
                                   left_mean=left.mean(),right_mean=right.mean(),**res))
                if hset=='pooled' and q!='500':
                    print(repl,q,x,y,'%.3f [%.3f,%.3f]'%(res['mean'],res['lower'],res['upper']),res['wins'])
    save(out/'volume_comparisons.csv',paired)
    diag=[]
    for task,h0,q in [('volume',35,1000),('axion',35,1000),('mori',30,500)]:
        for hset in ('pooled','50'):
            recs={(int(r['h']),int(r['polytope_index']),int(r['start_index']),r['method']):r for r in existing
                  if r['task']==task and int(r['h'])>=h0 and hset in ('pooled',r['h'])}
            pts=sorted({k[:2] for k in recs})
            for target in ('random_pool','cached'):
                def utility(a,b):
                    return np.array([np.mean([float(recs[h,p,i,a]['u_'+str(b)]) for i in (0,1)]) for h,p in pts])
                left,right=utility('dpp',q//2),utility(target,q)
                diag.append(dict(task=task,h=hset,left='dpp',right=target,left_queries=q//2,right_queries=q,
                                 left_mean=left.mean(),right_mean=right.mean(),**paired_stats(left-right)))
    save(out/'unequal_budget.csv',diag)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)

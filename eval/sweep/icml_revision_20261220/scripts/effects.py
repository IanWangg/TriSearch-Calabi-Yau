"""Rebuild paired statistics and audited differences from the published files."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import math
import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_pair(row,values):
    delta=values[0]-values[1]
    assert len(delta)==int(row['n'])
    assert (np.sum(delta>0), np.sum(delta==0), np.sum(delta<0))==tuple(int(row[k]) for k in ('wins','ties','losses'))
    boot=np.random.default_rng(194).choice(delta,(20000,len(delta))).mean(axis=1)
    bounds=np.percentile(boot,[2.5,97.5])
    np.testing.assert_allclose([values[0].mean(),values[1].mean(),delta.mean(),*bounds],
                               [float(row[k]) for k in ('left_mean','right_mean','mean','lower','upper')],
                               rtol=0,atol=1e-11)


def main(folder):
    panel=read(folder/'volume_repeats.csv')
    runs={(int(r['h']),int(r['polytope_index']),int(r['start_index']),r['method'],int(r['replicate'])):r
          for r in panel}
    assert len(runs)==len(panel)==600
    pts=sorted(set(key[:2] for key in runs))
    assert len(pts)==30
    for (h,p,i,method,j),r in runs.items():
        curve=[float(r['u_'+q]) for q in ['0','50','100','250','500','1000']]
        assert np.all(np.isfinite(curve)) and curve==sorted(curve)
        assert r['u_0']==runs[h,p,i,'dpp',0]['u_0']
    comparisons=read(folder/'volume_comparisons.csv')
    assert len(comparisons)==216
    for r in comparisons:
        points=[(h,p) for h,p in pts if r['h'] in ('pooled',str(h))]
        reps=(0,1) if r['replicate']=='both' else (int(r['replicate']),)
        vals=np.array([[np.mean([float(runs[h,p,i,r[key],j]['u_'+r['queries']])
                                for i in (0,1) for j in reps]) for h,p in points] for key in ('left','right')])
        check_pair(r,vals)
    audited=defaultdict(list)
    def key(r):
        method,j=r['arm'].split('_r')
        return int(r['h']),int(r['polytope_index']),int(r['start_index']),method,int(j)
    for r in read(folder/'solution_audit.csv'):
        audited[key(r)].append(r)
    sensitivity={}
    for r in read(folder/'reranking.csv'):
        k=key(r)
        cases=audited[k]
        assert len(cases)==int(r['candidates']) and sorted(int(c['rank']) for c in cases)[:5]==[1,2,3,4,5]
        assert all(int(c['rank'])<=5 or c['retry']=='True' for c in cases)
        winner,=[c for c in cases if c['winning']=='True']
        assert float(winner['original_log_volume'])==float(r['recorded'])==float(runs[k]['u_1000'])
        assert float(r['recomputed'])==float(winner['exact_log_volume'])
        assert max(float(c['exact_log_volume']) for c in cases)==float(r['reranked'])
        sensitivity[k]=r
    assert set(sensitivity)==set(audited)==set(runs)
    summaries=read(folder/'sensitivity.csv')
    assert len(summaries)==72
    for r in summaries:
        points=[(h,p) for h,p in pts if r['h'] in ('pooled',str(h))]
        vals=np.array([[np.mean([float(sensitivity[h,p,i,r[key],j][r['measure']])
                                for i in (0,1) for j in (0,1)]) for h,p in points] for key in ('left','right')])
        check_pair(r,vals)
    print('Verified 600 trajectories, 216 paired contrasts, 600 shortlists and 72 sensitivity comparisons.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('supplement',type=Path)
    main(parser.parse_args().supplement)

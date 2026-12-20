"""Merge independently computed proofs and measure sensitivity to reranking."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import argparse
import csv
import json
import os
import numpy as np
from solutions import ROOT
from analyze import save, paired_stats, COMPARISONS
from export_audit import main as export

res=ROOT/'results'


def merge(out):
    out.mkdir(exist_ok=True,parents=True)
    parts=defaultdict(dict)
    for source in ('certificates','shortlist','legacy_cert'):
        directory=res/source
        for c in map(json.loads,(directory/'cases.jsonl').open()):
            a=c['h'],c['polytope_index'],c['start_index'],c['arm']
            assert c['query'] not in parts[a]
            parts[a][c['query']]=c
            key=c['state_sha256']
            for ext in ('.json','.npz'):
                path=directory/(key+ext)
                dest=out/path.name
                if dest.exists():
                    assert path.read_bytes()==dest.read_bytes() or ext=='.npz'
                else:
                    os.link(path,dest)
    assert len(parts)==600
    cases=[]
    for (h,p,i,arm),subset in sorted(parts.items()):
        src='legacy35' if h==35 and arm in ('dpp_r0','permuted_r0','random_r0') else f'h{h}'
        queries=list(map(json.loads,(res/src/'queries'/arm/f'p{p}_s{i}.jsonl').open()))
        assert len(queries)==1001
        for rank,q in enumerate(sorted(queries,key=lambda r:-r['objective']),start=1):
            c=subset.get(q['query'])
            if not c:
                assert rank>5
                continue
            assert c['winning']==(rank==1) and c['state_sha256']==q['state_sha256']
            assert rank<=5 or c['retry']
            cases.append({**c,'rank':rank})
    with (out/'cases.jsonl').open('w') as f:
        for c in cases:
            print(json.dumps(c),file=f)
    assert len(cases)==sum(map(len,parts.values()))
    print('Audited',len(cases),'candidate records.')


def report(directory,dest):
    records=[]
    groups=defaultdict(list)
    for c in map(json.loads,(directory/'cases.jsonl').open()):
        pr=json.loads((directory/f"{c['state_sha256']}.json").read_text())
        key=c['h'],c['polytope_index'],c['start_index'],c['arm']
        r={k:pr[k] for k in ('exact_log_volume','original_log_volume','replay_log_volume','violation','exact_volume')}
        r.update(c)
        r['error']=r['exact_log_volume']-r['original_log_volume']
        records.append(r)
        groups[key].append(r)
    summary=[]
    for h in (35,50,'pooled'):
        for arm in ['dpp','quota','local','random','permuted','all']:
            matched=[c for c in records if (h=='pooled' or c['h']==h) and (arm=='all' or c['arm'].split('_')[0]==arm)]
            for typ in ['winner','retry','top5','all']:
                candidates=[r for r in matched if typ=='all' or (typ=='winner' and r['winning']) or
                            (typ=='retry' and r['retry']) or (typ=='top5' and r['rank']<=5)]
                if candidates:
                    summary.append(dict(h=h,arm=arm,subset=typ,n=len(candidates),
                        rescaled=sum(r['retry'] for r in candidates),
                        max_violation=max(r['violation'] for r in candidates),
                        max_abs_error=max(abs(r['error']) for r in candidates),
                        median_abs_error=np.median([abs(r['error']) for r in candidates]),
                        signed_mean=np.mean([r['error'] for r in candidates]),
                        max_replay_error=max(abs(r['replay_log_volume']-r['original_log_volume']) for r in candidates)))
    save(dest/'audit_summary.csv',summary)
    sensitivity=[]
    stored={}
    for k,rs in sorted(groups.items()):
        h,p,i,arm=k
        a,j=arm.split('_r')
        w,=[r for r in rs if r['winning']]
        strongest=max(rs,key=lambda r:Fraction(r['exact_volume']))
        for name,r in [('recorded',w),('recomputed',w),('reranked',strongest)]:
            stored[h,p,i,a,int(j),name]=r['original_log_volume'] if name=='recorded' else r['exact_log_volume']
        sensitivity.append(dict(h=h,polytope_index=p,start_index=i,arm=arm,
                                candidates=len(rs),retries=sum(r['retry'] for r in rs),
                                recorded_query=w['query'],best_checked_query=strongest['query'],
                                best_checked_rank=strongest['rank'],recorded=w['original_log_volume'],
                                recomputed=w['exact_log_volume'],reranked=strongest['exact_log_volume'],
                                gap=strongest['exact_log_volume']-w['exact_log_volume']))
    save(dest/'reranking.csv',sensitivity)
    print('Different winner',sum(r['best_checked_rank']>1 for r in sensitivity),
          'from outside top five',sum(r['best_checked_rank']>5 for r in sensitivity),
          'max gap',max(r['gap'] for r in sensitivity))
    table=[]
    for scale in [35,50,'pooled']:
        pts=sorted({(h,p) for h,p,i,a in groups if scale=='pooled' or h==scale})
        for name in ['recorded','recomputed','reranked']:
            def vals(a):
                return np.array([np.mean([stored[h,p,i,a,j,name] for i in (0,1) for j in (0,1)]) for h,p in pts])
            for a,b in COMPARISONS:
                x,y=vals(a),vals(b)
                table.append(dict(h=scale,measure=name,left=a,right=b,left_mean=x.mean(),right_mean=y.mean(),
                                  **paired_stats(x-y)))
    save(dest/'sensitivity.csv',table)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    combined=res/'combined'
    merge(combined)
    report(combined,args.dest)
    export(combined,args.dest)

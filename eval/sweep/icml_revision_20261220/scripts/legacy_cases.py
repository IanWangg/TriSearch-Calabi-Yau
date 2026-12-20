"""Complete the numerical panel with the archival h=35 trajectories."""
import argparse
import json
from solutions import ROOT, extract
from pathlib import Path

def prepare(partial):
    folder=ROOT/'results/legacy_cert'
    folder.mkdir(exist_ok=True,parents=True)
    cases=extract(35,partial=partial,group='legacy35')
    results=ROOT/'results/legacy35'
    for run in map(json.loads,(results/'rollouts.jsonl').open()):
        p,i,arm=run['polytope_index'],run['start_index'],run['algorithm']
        data=results/'queries'/arm/f'p{p}_s{i}.jsonl'
        for rank,q in enumerate(sorted(map(json.loads,data.open()),key=lambda r:-r['objective'])[:5],start=1):
            if rank==1 or any(c['arm']==arm and c['polytope_index']==p and c['start_index']==i and
                              c['query']==q['query'] for c in cases):
                continue
            cases.append(dict(h=35,polytope_index=p,start_index=i,arm=arm,
                              winning=False,retry=False,rank=rank,**q))
    with (folder/'cases.jsonl').open('w') as f:
        for c in sorted(cases,key=lambda r:(r['h'],r['polytope_index'],r['start_index'],r['arm'],r['query'])):
            print(json.dumps(c),file=f)
    print('Archival h=35',len(cases),'states')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    prepare(parser.parse_args().partial)

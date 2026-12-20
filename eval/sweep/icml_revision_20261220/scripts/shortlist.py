"""Additional sensitivity analysis of the four runners-up on every new path."""
import json
import argparse
from pathlib import Path
from solutions import ROOT, get_retries

def select(folder, partial):
    folder.mkdir(exist_ok=True,parents=True)
    count=0
    selected=[]
    for h in [35,50]:
        src=ROOT/f'results/h{h}'
        flagged=get_retries(ROOT/f'logs/h{h}.log')
        for run in map(json.loads,(src/'rollouts.jsonl').open()):
            count+=1
            p,i,arm=run['polytope_index'],run['start_index'],run['algorithm']
            queries=list(map(json.loads,(src/'queries'/arm/f'p{p}_s{i}.jsonl').open()))
            assert len(queries)==1001
            for rank,q in enumerate(sorted(queries,key=lambda r:-r['objective'])[:5],start=1):
                if rank==1 or q['state_sha256'] in flagged:
                    continue  # already audited separately
                selected.append(dict(h=h,polytope_index=p,start_index=i,arm=arm,
                                     winning=False,retry=False,rank=rank,**q))
    if not partial:
        assert count==480
    with (folder/'cases.jsonl').open('w') as f:
        for c in sorted(selected,key=lambda r:(r['h'],r['polytope_index'],r['start_index'],r['arm'],r['rank'])):
            print(json.dumps(c),file=f)
    print('Additional states',len(selected),'from',count,'complete trajectories')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    select(ROOT/'results/shortlist',args.partial)

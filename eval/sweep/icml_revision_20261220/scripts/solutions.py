"""Extract measured optima and all states whose unit-stretch solve triggered rescaling."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def get_retries(log, directory=None):
    # A checkout has the recorded retry hashes, without machine-specific logs.
    # Only use them for the exact set of rollouts that produced the archive.
    if directory is None:
        directory = ROOT / "results" / log.stem
    manifest = directory / "rescaled_states.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text())
        digest = hashlib.sha256((directory / "rollouts.jsonl").read_bytes()).hexdigest()
        if digest == recorded["rollouts_sha256"]:
            return set(recorded["state_sha256"])
    data = log.read_text()
    pattern = r"RuntimeWarning: max_kcup mosek tip solver failed for state '([^']+)'; retrying with rescaled mosek\."
    keys = re.findall(pattern, data)
    assert data.count("retrying with rescaled mosek.") == len(keys), log
    assert "retrying with osqp." not in data and "retrying with cvxopt." not in data, log
    return {hashlib.sha256(k.encode()).hexdigest() for k in keys}


def extract(h, test=False, partial=False, group=None):
    group=group or f'h{h}'
    directory = ROOT / f'results/{group}'
    old = {(int(r['polytope_index']),int(r['start_index']),r['method']): r
           for r in csv.DictReader((ROOT/'results/supplement/per_start.csv').open())
           if r['task']=='volume' and int(r['h'])==h}
    runs = list(map(json.loads, (directory/'rollouts.jsonl').read_text().splitlines()))
    traces = directory/'queries'
    hashes = {(int(r['polytope_index']),int(r['start_index'])):r['reconstructed_codebook_sha256']
              for r in csv.DictReader((ROOT/'results/supplement/instances.csv').open()) if int(r['h'])==h}
    expected = {(p,i,r['name']) for p,i in hashes for r in json.load((ROOT/f'configs/{group}.json').open())}
    if test:
        runs = []
        for path in sorted(traces.glob('dpp_r0/*.partial')):
            if len(path.read_text().splitlines()) < 20:
                continue
            p, start = map(int, re.fullmatch('p([0-9]+)_s([0-9]+)',path.stem).groups())
            runs.append(dict(algorithm=path.parent.name,polytope_index=p,start_index=start))
            if len(runs)==1:
                break
    assert len(runs) == len(set((r['polytope_index'],r['start_index'],r['algorithm']) for r in runs))
    if not test and not partial:
        assert set((r['polytope_index'],r['start_index'],r['algorithm']) for r in runs)==expected
    retries = get_retries(ROOT/f'logs/{group}.log')
    found, cases = set(), []
    for run in runs:
        p, i, arm = run['polytope_index'], run['start_index'], run['algorithm']
        path = traces / arm / f'p{p}_s{i}.jsonl'
        if test:
            path = path.with_suffix('.partial')
        queries = list(map(json.loads,path.read_text().splitlines()))
        assert all(q['version']==1 and q['query']==j and q['objective']>0 for j,q in enumerate(queries))
        assert len(set(tuple(q['dna']) for q in queries))==len(queries)
        if not test:
            assert run['objective_queries']==1000==len(queries)-1 and run['budget_overshoot']==0
            assert run['termination_reason']=='budget_exhausted'
            assert run['codebook_sha256']==hashes[p,i],(p,i,arm)
            assert run['curve']['0']==float(old[p,i,'dpp']['u_0'])
            for k,v in run['curve'].items():
                assert v==math.log(max(q['objective'] for q in queries[:int(k)+1]))
            control = {'dpp_r0':'dpp','random_r0':'random_pool','permuted_r0':'permuted_scores'}.get(arm)
            if control:
                original=old[p,i,control]
                assert int(original['seed'])==run['seed']
                assert all(v==float(original['u_'+k]) for k,v in run['curve'].items()),(p,i,arm)
        best=max(queries,key=lambda q:q['objective'])
        for q in queries:
            key=q['state_sha256']
            if key in retries:
                found.add(key)
            if q==best or key in retries:
                cases.append(dict(h=h,polytope_index=p,start_index=i,arm=arm,
                                  winning=q==best,retry=key in retries,**q))
    if not test and not partial:
        assert found==retries, retries-found
    return cases


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--folder',type=Path,default=ROOT/'results/certificates')
    args=parser.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    cases=[]
    for h in [35,50]:
        records=extract(h,test=args.test,partial=args.partial)
        print(h,'optima',sum(c['winning'] for c in records),'retries',sum(c['retry'] for c in records))
        cases.extend(records)
    with (args.folder/'cases.jsonl').open('w') as f:
        for c in sorted(cases,key=lambda r:(r['h'],r['polytope_index'],r['start_index'],r['arm'],r['query'])):
            print(json.dumps(c),file=f)


if __name__=='__main__':
    main()

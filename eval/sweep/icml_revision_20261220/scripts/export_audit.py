"""Pack sparse evidence for independent offline checking of all certified states."""
import argparse
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import shutil
import zipfile

def main(directory, destination):
    cases=list(map(json.loads,(directory/'cases.jsonl').open()))
    problems=defaultdict(dict)
    proofs={}
    for c in cases:
        key=c['state_sha256']
        if key not in proofs:
            obj=json.loads((directory/f'{key}.json').read_text())
            proofs[key]=obj
            problems[obj['h'],obj['polytope_index']][key]=obj
        assert proofs[key]['dna']==c['dna']
        assert proofs[key]['replay_retry']==c['retry']
    destination.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(destination/'certificates.zip','w',zipfile.ZIP_DEFLATED,compresslevel=7) as bundle:
        for (h,p),states in problems.items():
            # Every stored row list is lexicographically sorted. Use a shared
            # dictionary and a binary inclusion mask to remove repetition.
            data={k:np.load(directory/f'{k}.npz')['rows'] for k in states}
            width=2*h
            keys={k:[v.tobytes() for v in r] for k,r in data.items()}
            order=sorted({q for lst in keys.values() for q in lst}, key=lambda q:tuple(np.frombuffer(q,dtype='<i2')))
            index={v:i for i,v in enumerate(order)}
            bundle.writestr(f'R_{h}_{p}.bin',b''.join(order))
            for k,pr in states.items():
                mask=np.zeros(len(order),dtype=np.uint8)
                mask[[index[t] for t in keys[k]]]=1
                assert mask.sum()==pr['rows']
                bundle.writestr(f'{k}.mask',np.packbits(mask).tobytes())
                bundle.writestr(f'{k}.json',json.dumps(pr,separators=(',',':')))
        bundle.writestr('cases.jsonl',(directory/'cases.jsonl').read_bytes())
    rows=[]
    for c in cases:
        pr=proofs[c['state_sha256']]
        r={k:c[k] for k in ('h','polytope_index','start_index','arm','query','winning','retry','state_sha256')}
        r['rank']=c.get('rank',1 if c['winning'] else '')
        r.update({k:pr[k] for k in ('rows','original_log_volume','replay_log_volume','violation','exact_log_volume')})
        r['exact_minus_recorded']=r['exact_log_volume']-r['original_log_volume']
        rows.append(r)
    with (destination/'solution_audit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    # All new trajectories supply the winning face tuple, including h=35.
    with gzip.open(destination/'winning_faces.jsonl.gz','wt') as f:
        for r in cases:
            if r['winning']:
                pr=proofs[r['state_sha256']]
                print(json.dumps({**r,'codebook_sha256':pr['codebook_sha256'],
                                  'restrictions':pr['restrictions']},separators=(',',':')),file=f)
    print('Certified',len(proofs),'unique states,',len(cases),'records')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('destination',type=Path)
    a=parser.parse_args()
    main(a.directory,a.destination)

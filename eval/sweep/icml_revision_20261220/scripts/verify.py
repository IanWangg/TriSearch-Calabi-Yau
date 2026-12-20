"""Verify the published optimality certificates using only NumPy and Python."""
from collections import defaultdict
import csv
from pathlib import Path
import math
import json
import hashlib
import zipfile
from contextlib import contextmanager
import tarfile
import argparse
import numpy as np
from certificate import verify


@contextmanager
def archive(directory):
    filename=directory/'certificates.tar.xz'
    if filename.exists():
        with tarfile.open(filename,'r|xz') as f:
            blobs={r.name:f.extractfile(r).read() for r in f if r.isfile()}
        yield blobs.__getitem__
    else:
        with zipfile.ZipFile(directory/'certificates.zip') as z:
            yield z.read


def check(directory):
    if not __debug__:
        raise RuntimeError('Run without the Python -O flag')
    records=list(csv.DictReader((directory/'solution_audit.csv').open()))
    checked=set()
    groups=defaultdict(list)
    with archive(directory) as read:
        cases=list(map(json.loads,read('cases.jsonl').splitlines()))
        assert len(cases)==len(records)
        for c,r in zip(cases,records):
            h,p=c['h'],c['polytope_index']
            key=c['state_sha256']
            pr=json.loads(read(key+'.json'))
            assert pr['state_sha256']==key==r['state_sha256']
            assert pr['h']==h and pr['polytope_index']==p and pr['dna']==c['dna']
            assert abs(math.log(c['objective'])-pr['original_log_volume'])<1e-12
            assert c['winning']==(r['winning']=='True') and c['retry']==(r['retry']=='True')==pr['replay_retry']
            assert c['arm']==r['arm'] and c['query']==int(r['query']) and c['start_index']==int(r['start_index'])
            assert h==int(r['h']) and p==int(r['polytope_index'])
            assert float(r['exact_log_volume'])==pr['exact_log_volume']
            assert float(r['original_log_volume'])==pr['original_log_volume']
            assert float(r['replay_log_volume'])==pr['replay_log_volume']
            assert abs(float(r['exact_minus_recorded'])-(pr['exact_log_volume']-pr['original_log_volume']))<1e-12
            assert float(r['violation'])==pr['violation']
            if 'rank' in c:
                assert c['rank']==int(r['rank'])
            if key not in checked:
                all_rows=np.frombuffer(read(f'R_{h}_{p}.bin'),dtype='<i2').reshape(-1,h)
                mask=np.unpackbits(np.frombuffer(read(key+'.mask'),dtype='u1'))[:len(all_rows)]
                rows=all_rows[mask.astype(bool)]
                assert len(rows)==pr['rows']==int(r['rows'])
                assert hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest()==pr['rows_sha256']
                exact=verify(rows,pr['kappa'],pr['certificate'])
                assert str(exact)==pr['exact_volume']
                assert abs(math.log(exact)-pr['exact_log_volume'])<1e-12
                violation=max(0.,1.-float((rows @ np.array(pr['approximate_tip'])).min()))
                assert abs(violation-float(r['violation']))<1e-6
                checked.add(key)
            if c['winning']:
                groups[h,c['arm'].split('_')[0]].append(r)
    print('Verified',len(checked),'distinct rational certificates,',len(cases),'audit entries')
    for label,group in sorted(groups.items()):
        print(label,'wins audited',len(group),'rescaled',sum(r['retry']=='True' for r in group),
              'max violation',max(float(r['violation']) for r in group),
              'max |delta|',max(abs(float(r['exact_minus_recorded'])) for r in group))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('supplement',type=Path)
    check(parser.parse_args().supplement)

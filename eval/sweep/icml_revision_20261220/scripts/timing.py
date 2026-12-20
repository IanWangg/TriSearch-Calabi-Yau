"""Release the measured per-start times, checking every plotted group mean."""
import csv
import hashlib
from pathlib import Path
import json
import math
import sys
from statistics import mean

study = Path(__file__).resolve().parents[1]
src = study.parent / 'icml_controls_20261216/results/analysis/sources.csv'
def read(file):
    with Path(file).open() as f:
        return list(csv.DictReader(f))
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
original={(r['task'],r['h'],int(r['polytope_index']),int(r['start_index']),r['method']):r
          for r in read(study/'results/supplement/per_start.csv')}
cohort={(r['h'],int(r['polytope_index'])) for r in read(study/'results/supplement/instances.csv') if r['shared_figures_5_to_7']=='1'}
times=[]
for source in read(src):
    task,h,method=source['task'],source['h'],source['method']
    if method not in ('uniform','cached','dpp','random_pool','top_16'):
        continue
    data=Path(source['path']).read_bytes()
    assert source['sha256']==hashlib.sha256(data).hexdigest()
    for r in map(json.loads,data.splitlines()):
        if source['algorithm']!=r['algorithm']:
            continue
        p,i=r['polytope_index'],r['start_index']
        entry=original[task,h,p,i,method]
        assert int(entry['seed'])==r['seed']
        val=float(entry['u_'+entry['budget']])
        times.append(dict(task=task,h=h,polytope_index=p,start_index=i,method=method,
                          shared=int((h,p) in cohort),queries=r['objective_queries'],
                          wall_sec=r['wall_sec'],score_sec=r['score_sec'],utility=val))
assert len(times)==1200
names={'Uniform Jump':'uniform','CYOpt (cached)':'cached','Random Pool':'random_pool','CYJump':'dpp'}
for rec in read(study/'results/pareto/pareto_frontier.csv'):
    group=[v for v in times if v['shared'] and v['task']==rec['task'] and v['h']==rec['h'] and v['method']==names[rec['method']]]
    assert len(group)==20 and math.isclose(mean(r['wall_sec'] for r in group)/60,float(rec['minutes']))
    assert math.isclose(mean(r['utility'] for r in group)*(-1 if rec['task']=='mori' else 1),float(rec['value']))
with (out/'timing.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(times[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(times)
print('All 36 Pareto points reproduced.')

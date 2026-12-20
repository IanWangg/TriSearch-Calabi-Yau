"""Validate the fixed local flip rule using first-round validation groups only."""
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np
import torch
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent / 'icml_permutation_20261220/scripts'))
import cpu_pyg
from local_flip import LocalFlipScore

def check(h):
    home = root.parent / 'zero_shot_prior_20261124/data/trajectories_r1'
    stem = home / f'dev_h11_{h}'
    data = torch.load(f'{stem}_polytopes.pt', weights_only=False, map_location='cpu')
    groups = defaultdict(list)
    for r in map(json.loads, stem.with_suffix('.jsonl').read_text().splitlines()):
        if r['feasible'] and r['parent_dna'] is not None:
            groups[r['polytope_index'], r['start_index'], r['generation_index']].append(r)
    scorer = LocalFlipScore()
    per_poly = defaultdict(list)
    for (p, start, g), rows in groups.items():
        if len(rows)<2:
            continue
        meta = data[p]
        parent = list(meta['base_restrictions'])
        for pos, val in enumerate(rows[0]['parent_dna']):
            face = meta['pos_to_canon_face'][pos]
            parent[face] = (parent[face][0], meta['codebook'][meta['interesting'][pos]][val])
        edits = []
        for r in rows:
            pos = r['dna_position']
            assert meta['pos_to_canon_face'][pos] == r['canon_face']
            edits.append((r['canon_face'],meta['codebook'][meta['interesting'][pos]][r['dna'][pos]]))
        scores = scorer.score_single_face_mutations(meta['configuration'], parent, edits)[0]
        vals = np.array([r['lnV'] for r in rows])
        per_poly[p].append([vals[scores==scores.max()].mean()-vals.mean(),vals[scores==scores.min()].mean()-vals.mean()])
    means=np.array([np.mean(v,axis=0) for v in per_poly.values()])
    print(h,len(per_poly),sum(map(len,per_poly.values())),means.mean(axis=0),flush=True)
    return [dict(h=h,polytope_index=p,groups=len(v),few_gain=np.mean(v,axis=0)[0],many_gain=np.mean(v,axis=0)[1]) for p,v in sorted(per_poly.items())]

if __name__ == '__main__':
    results = sum([check(h) for h in (20,25,30)],[])
    (root/'results/validation.json').write_text(json.dumps(results,indent=2)+'\n')

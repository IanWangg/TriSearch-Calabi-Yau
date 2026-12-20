"""Assemble a portable, restricted-weight replay of the frozen models."""
from pathlib import Path
import shutil
import json
import hashlib
import zipfile
import torch
import sys

study=Path(__file__).resolve().parents[1]
target=Path(sys.argv[1])
target.mkdir(exist_ok=True,parents=True)
def put(path,dest=None):
    out=target/(dest or path)
    out.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(path,out)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for pkg,modules in {
    'core':'cy_bounded_cache cy_state_history cy_process_runtime cytools_config cy_two_face_data mori_extremal_rays two_face_geometry_v2 two_face_invariant_features',
    'mdp':'cy_rollout cy_state_record cy_geometry_worker cy_graph',
    'eval':'config rollout',
    'eval/algorithm':'base rl cyopt_ga face_mutation surrogate_face_befs',
    'models':'cy_state_surrogate'
}.items():
    for module in modules.split():
        put(f'{pkg}/{module}.py')
    (target/pkg/'__init__.py').write_text('')
for path in Path('reward_functions').glob('*.py'):
    put(path)
for file in ['core/cytools_config.py','eval/algorithm/surrogate_face_befs.py']:
    path=target/file
    text=path.read_text().replace('"/home/yiranwang/mosek/mosek.lic"', 'str(Path.home() / "mosek" / "mosek.lic")')
    text=text.replace('weights_only=False','weights_only=True')
    path.write_text(text)
for name in ['replay.py','local_flip.py','certificate.py','audit.py','verify.py','effects.py']:
    put(study/'scripts'/name,name)
put(study.parent/'icml_permutation_20261220/scripts/cpu_pyg.py','cpu_pyg.py')
for name in ['instances.csv','starts.jsonl','per_start.csv']:
    put(study/'results/supplement'/name,name)
for name in ['README.md','requirements.txt','environment.yml']:
    file=study/'configs'/name
    if file.exists():
        put(file,name)
cfg=dict(face_seed=0,max_points=12,samples=1000,jitter=1e-6,
         search=dict(pool_size=128,mutations_per_parent=16,selection_rule='dpp',
                     dpp_lambda=1.,dpp_sigma=.7,dpp_orth_score=False),
         ensembles={})
for task,name in [('volume','max_kcup'),('axion','max_lightest_axion_f'),('mori','min_mori_cap')]:
    folder=study.parent/('zero_shot_prior_20261124/checkpoints/phase4' if task=='volume'
                         else f'multi_objective_prior_20261129/checkpoints/{name}/r2')
    members=[]
    for seed in range(3):
        path=folder/f'r2_v2_s{seed}.pt'
        original=torch.load(path,map_location='cpu',weights_only=True)
        assert set(original)=={'model','config','best_epoch'}
        out=f'weights/{task}_{seed}.pt'
        put(path,out)
        members.append(dict(seed=seed,checkpoint=out,sha256=digest(path),epoch=int(original['best_epoch']),
                            architecture=original['config']))
    cfg['ensembles'][task]=dict(objective=name,budget=500 if task=='mori' else 1000,members=members)
(target/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
if (target/'reference.json').exists() and len(sys.argv)>2:
    files=[p for p in sorted(target.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256SUMS']
    assert all('/home/yiranwang' not in p.read_text() for p in files if p.suffix in ('.py','.md','.txt','.json','.yml'))
    manifest=target/'SHA256SUMS'
    manifest.write_text(''.join(f'{digest(f)}  {f.relative_to(target)}\n' for f in files))
    with zipfile.ZipFile(sys.argv[2],'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files+[manifest]:
            z.write(f,Path('cyjump')/f.relative_to(target))

"""Prespecify both search seeds. Leave the face sampling seed at zero."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
base = json.loads((root.parent / "icml_permutation_20261220/configs/aligned_scores.json").read_text())[0]
for h in [35, 50]:
    specs = []
    for seed in [0, 1]:
        for name, rule in [('dpp','dpp'), ('permuted','dpp_permuted_scores'),
                           ('random','top_m'), ('quota','face_stratified'), ('local','face_stratified')]:
            if seed == 0 and h == 35 and name in ['dpp', 'permuted', 'random']:
                continue
            arm = f"{name}_r{seed}"
            cfg = dict(base, selection_rule=rule, search_seed=seed, name=arm,
                       trace_dir=f"eval/sweep/{root.name}/results/h{h}/queries")
            if name in ['random','local']:
                del cfg['checkpoints']
            if name == 'random':
                cfg.update(kind='random_pool', rollout_seed_name='face_mutation_befs_randomK')
            if name == 'local':
                cfg.update(local_flip_score=True)
            specs.append(cfg)
    (root / f"configs/h{h}.json").write_text(json.dumps(specs, indent=2)+'\n')

# Additional replays recover the missing geometry for the original h=35 arms.
legacy=[cfg for cfg in json.loads((root/"configs/h50.json").read_text()) if cfg["name"] in ("dpp_r0","permuted_r0","random_r0")]
for cfg in legacy:
    cfg["trace_dir"]=f"eval/sweep/{root.name}/results/legacy35/queries"
(root/"configs/legacy35.json").write_text(json.dumps(legacy,indent=2)+'\n')

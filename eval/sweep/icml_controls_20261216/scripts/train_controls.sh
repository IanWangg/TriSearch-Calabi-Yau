#!/usr/bin/env bash
# From the project root in the sage environment. One GPU for each loss.
set -eu
study=eval/sweep/icml_controls_20261216
prior=eval/sweep/zero_shot_prior_20261124
mkdir -p "$study"/{logs,checkpoints,results/training}
loss="${1:?choose pair_unif or std_mse}"
case "$loss" in pair_unif|std_mse) ;; *) exit 2 ;; esac
for seed in 1 2; do
    run="r2_v2_${loss}_s${seed}"
    if [ -s "$study/results/training/$run.json" ] && [ -s "$study/checkpoints/$run.pt" ]; then
        continue
    fi
    echo "$(date -u) start $run on GPU $2"
    python "$prior"/scripts/phase2_train_prior.py --train --no-wandb \
        --cache-dir "$prior/cache/r2_states" --out-dir "$study/results/training" \
        --ckpt-dir "$study/checkpoints" --seed "$seed" --gpu "$2" \
        --variant "v2_circuits_pd_$loss" --run-name "$run" \
        --global-mix-ratio 0.5 --max-epochs 35 --patience 8 --lr 3e-4 \
        --dropout 0.10 --weight-decay 5e-4 --batch-groups 12 --grad-accum 2 \
        >> "$study/logs/$run.log" 2>&1
    echo "$(date -u) finished $run"
done

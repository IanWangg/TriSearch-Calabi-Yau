#!/usr/bin/env bash
set -euo pipefail
s=eval/sweep/icml_revision_20261220
group=$1
h=$1
case "$h" in
   35) n=20 ;;
   legacy35) n=20; h=35 ;;
   50) n=10 ;;
   *) exit 2 ;;
esac
export CY_EVAL_MOSEK_NUM_THREADS=1
if [[ "$group" != legacy35 ]]; then group="h$h"; fi
export PYTHONPATH="$PWD/eval/sweep/checkpoint_600_h11_50/scripts/solver_bootstrap:$PWD" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export CYTOOLS_REGULARITY_BACKEND=mosek MOSEKLM_LICENSE_FILE="${MOSEKLM_LICENSE_FILE:-$HOME/mosek/mosek.lic}" WANDB_MODE=disabled
mkdir -p "$s"/{logs,results}
exec >> "$s/logs/$group.log" 2>&1
date -u
python "$s/scripts/launch.py" --samples-file "data/cy/favorable_large_v1/train/h11_${h}.samples.jsonl" \
    --specs-json "$s/configs/$group.json" --out-dir "$s/results/$group" \
    --max-polytopes "$n" --num-starts 2 --budget 1000 --seed 0 --per-start-tasks \
    --max-tasks-per-child 0 --cpu-workers "$2"
date -u

#!/usr/bin/env bash
set -euo pipefail
a=eval/sweep/icml_permutation_20261220
h=$1
case "$h" in
    35) n=20 ;;
    50) n=10 ;;
    *) exit 2 ;;
esac
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export CYTOOLS_REGULARITY_BACKEND=mosek MOSEKLM_LICENSE_FILE="$HOME/mosek/mosek.lic" WANDB_MODE=disabled
arm=${3:-permuted_scores}
case "$arm" in
    permuted_scores|aligned_scores) ;;
    *) exit 2 ;;
esac
name="volume_h${h}_${arm}"
mkdir -p "$a"/{logs,results}
exec >> "$a/logs/$name.log" 2>&1
echo "$(date -u) launching $name, workers=$2"
python "$a/scripts/cpu_entry.py" --samples-file "data/cy/favorable_large_v1/train/h11_${h}.samples.jsonl" \
    --specs-json "$a/configs/$arm.json" --out-dir "$a/results/$name" \
    --max-polytopes "$n" --num-starts 2 --budget 1000 --seed 0 --per-start-tasks \
    --max-tasks-per-child 0 --cpu-workers "$2"
echo "$(date -u) finished $name"

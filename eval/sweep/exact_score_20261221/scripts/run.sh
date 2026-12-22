#!/usr/bin/env bash
set -euo pipefail
study=eval/sweep/exact_score_20261221
case "$1" in
  35) count=20 ;;
  50) count=10 ;;
  *) exit 2 ;;
esac
export CY_EVAL_MOSEK_NUM_THREADS=1 CPU_ONLY_PYG=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/eval/sweep/checkpoint_600_h11_50/scripts/solver_bootstrap:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export CYTOOLS_REGULARITY_BACKEND=mosek MOSEKLM_LICENSE_FILE="${MOSEKLM_LICENSE_FILE:-$HOME/mosek/mosek.lic}" WANDB_MODE=disabled
mkdir -p "$study"/{logs,results}
exec >> "$study/logs/h$1.log" 2>&1
date -u
python eval/sweep/icml_revision_20261220/scripts/launch.py \
    --samples-file "data/cy/favorable_large_v1/train/h11_$1.samples.jsonl" \
    --specs-json "$study/configs/h$1.json" --out-dir "$study/results/h$1" \
    --max-polytopes "$count" --num-starts 2 --budget 1000 --seed 0 --per-start-tasks \
    --max-tasks-per-child 0 --cpu-workers "$2"
date -u

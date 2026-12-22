#!/usr/bin/env bash
set -euo pipefail
source eval/sweep/face_quota_20261221/scripts/env.sh
export CPU_ONLY_PYG=1 CUDA_VISIBLE_DEVICES=""
unset CY_MORI_DIRECT_LP
task=$1 h=$2 workers=$3
case "$h" in
    30) samples="data/cy/favorable_v1/test/h11_30.samples.jsonl"; n=15 ;;
    35) samples="data/cy/favorable_large_v1/train/h11_35.samples.jsonl"; n=20 ;;
    50) samples="data/cy/favorable_large_v1/train/h11_50.samples.jsonl"; n=10 ;;
    *) exit 2 ;;
esac
case "$task" in
    axion) metric=max_lightest_axion_f; budget=1000 ;;
    mori) metric=min_mori_cap; n=10; budget=500 ;;
    *) exit 2 ;;
esac
name=${task}_h${h}
case "${4:-quota}" in
    quota) ;;
    exact_score) study=eval/sweep/exact_score_20261221 ;;
    *) exit 2 ;;
esac
mkdir -p "$study"/{logs,results}
exec >> "$study/logs/$name.log" 2>&1
date -u
python eval/sweep/face_quota_20261221/scripts/launch.py \
   --objective "$metric" --samples-file "$samples" --specs-json "$study/configs/$name.json" \
   --out-dir "$study/results/$name" --max-polytopes "$n" --num-starts 2 --budget "$budget" \
   --seed 0 --per-start-tasks --max-tasks-per-child 0 --cpu-workers "$workers" --surrogate-cpu
date -u

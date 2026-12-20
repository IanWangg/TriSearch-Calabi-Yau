#!/usr/bin/env bash
# Use the original evaluators and their shared seed and budget rules.
set -eu
study=eval/sweep/icml_controls_20261216
prior=eval/sweep/zero_shot_prior_20261124
multi=eval/sweep/multi_objective_prior_20261129
objective=$1
h=$2
selector=$3
workers=$4
runner=("$prior/scripts/phase3_eval_befs.py")
budget=1000
polytopes=10
samples="data/cy/favorable_large_v1/train/h11_${h}.samples.jsonl"
if [ "$h" = 35 ]; then polytopes=20; fi
if [ "$h" = 30 ]; then
    samples="data/cy/favorable_v1/test/h11_30.samples.jsonl"
    polytopes=15
fi
case "$objective" in
    volume) ;;
    axion) runner=("$multi/scripts/eval_befs.py" --objective max_lightest_axion_f) ;;
    mori) runner=("$multi/scripts/eval_befs.py" --objective min_mori_cap); budget=500; polytopes=10 ;;
    *) exit 2 ;;
esac
unset CY_MORI_DIRECT_LP
if [ "$objective" = mori ] && [ "$h" = 30 ]; then export CY_MORI_DIRECT_LP=1; fi
name="${objective}_h${h}_${selector}"
mkdir -p "$study"/{logs,results}
echo "$(date -u) starting $name"
python "${runner[@]}" --samples-file "$samples" --specs-json "$study/configs/$selector.json" \
    --out-dir "$study/results/$name" --max-polytopes "$polytopes" --num-starts 2 \
    --budget "$budget" --seed 0 --per-start-tasks --max-tasks-per-child 0 \
    --cpu-workers "$workers" --gpu-ids 4 5 6 --gpu-workers-per-gpu "$workers" \
    >> "$study/logs/$name.log" 2>&1
echo "$(date -u) finished $name"

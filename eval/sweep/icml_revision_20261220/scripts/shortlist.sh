#!/usr/bin/env bash
set -euo pipefail
s=eval/sweep/icml_revision_20261220
export CY_EVAL_MOSEK_NUM_THREADS=1
export PYTHONPATH="$PWD/eval/sweep/checkpoint_600_h11_50/scripts/solver_bootstrap:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CYTOOLS_REGULARITY_BACKEND=mosek
export MOSEKLM_LICENSE_FILE="${MOSEKLM_LICENSE_FILE:-$HOME/mosek/mosek.lic}"
last=0
while true; do
    starts=$(cat "$s"/results/h{35,50}/rollouts.jsonl | wc -l)
    date -u
    if (( starts == 480 )); then
        break
    fi
    if (( starts >= last + 36 )); then
        python "$s/scripts/shortlist.py" --partial
        python "$s/scripts/audit.py" --folder "$s/results/shortlist" --workers 5
        last=$starts
    fi
    sleep 480
done
python "$s/scripts/shortlist.py"
python "$s/scripts/audit.py" --folder "$s/results/shortlist" --workers 14
echo "Additional checks complete."

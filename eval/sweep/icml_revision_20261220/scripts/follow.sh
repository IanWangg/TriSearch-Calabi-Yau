#!/usr/bin/env bash
# Collect complete searches only. A restart reuses already certified states.
set -euo pipefail
s=eval/sweep/icml_revision_20261220
export CY_EVAL_MOSEK_NUM_THREADS=1
export PYTHONPATH="$PWD/eval/sweep/checkpoint_600_h11_50/scripts/solver_bootstrap:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CYTOOLS_REGULARITY_BACKEND=mosek
export MOSEKLM_LICENSE_FILE="${MOSEKLM_LICENSE_FILE:-$HOME/mosek/mosek.lic}"
dest=${1:-build/icml_revision/data}
mkdir -p "$dest"
last=0
while true; do
    starts=$(cat "$s"/results/h{35,50}/rollouts.jsonl | wc -l)
    date -u
    echo "Complete rollouts: $starts / 480"
    if (( starts == 480 )); then
        break
    fi
    if (( starts >= last + 48 )); then
        python "$s/scripts/solutions.py" --partial
        python "$s/scripts/audit.py" --workers 4
        last=$starts
    fi
    if grep -q 'Traceback (most recent call last)' "$s"/logs/h{35,50}.log; then
        echo "Check evaluator log"
        exit 1
    fi
    sleep 600
done
python "$s/scripts/analyze.py" "$dest"
python "$s/scripts/solutions.py"
python "$s/scripts/audit.py" --workers 12
python "$s/scripts/export_audit.py" "$s/results/certificates" "$dest"
python "$s/scripts/verify.py" "$dest"
echo "Complete, audited and packaged."

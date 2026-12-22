#!/usr/bin/env bash
set -euo pipefail
source eval/sweep/face_quota_20261221/scripts/env.sh
base=eval/sweep/icml_revision_20261220/scripts
exact=eval/sweep/exact_score_20261221
cases=$exact/results/certificates
out=$exact/results/supplement
mkdir -p "$cases" "$out" "$exact/logs"
exec >> "$exact/logs/audit.log" 2>&1
last=0
while true; do
    done_count=$(cat "$exact"/results/h{35,50}/rollouts.jsonl | wc -l)
    if (( done_count == 120 )); then break; fi
    if (( done_count >= last + 24 )); then
        python "$exact/scripts/check.py" --prepare --partial
        python "$base/audit.py" --folder "$cases" --workers 6
        last=$done_count
    fi
    sleep 180
done
python "$exact/scripts/check.py" --prepare
python "$base/audit.py" --folder "$cases" --workers 12
python "$base/export_audit.py" "$cases" "$cases/packed"
python "$base/compress.py" "$cases/packed" "$out/certificates.tar.xz"
cp "$cases/packed/"{solution_audit.csv,winning_faces.jsonl.gz} "$out/"
python "$base/verify.py" "$out"
python "$exact/scripts/check.py"
date -u

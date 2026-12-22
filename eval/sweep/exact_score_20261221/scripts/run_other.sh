#!/usr/bin/env bash
# Pair the six Axion/Mori cells with the original Face Quota seed and workload.
set -euo pipefail
script=eval/sweep/face_quota_20261221/scripts/search.sh
pids=()
for spec in "mori 50 20" "axion 50 20" "axion 35 20" "mori 35 10" "axion 30 15" "mori 30 10"; do
    read -r task h workers <<< "$spec"
    bash "$script" "$task" "$h" "$workers" exact_score &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=$?
done
exit "$rc"

#!/usr/bin/env bash
set -euo pipefail
script=eval/sweep/face_quota_20261221/scripts/search.sh
bash "$script" axion 50 20 & high=$!
bash "$script" axion 35 40 & mid=$!
bash "$script" axion 30 30 & low=$!
rc=0
for pid in "$high" "$mid" "$low"; do
    wait "$pid" || rc=$?
done
exit "$rc"

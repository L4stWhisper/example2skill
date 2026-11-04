#!/usr/bin/env bash
set -euo pipefail
base=/root/autodl-tmp/example2skill
role=${1:?author or executor required}
case "$role" in author|executor) ;; *) exit 2 ;; esac
exec > "$base/logs/harness-probe-$role.log" 2>&1
cd "$base/coordinator/experiments/gpu"
/root/miniconda3/bin/python harness_probe.py --role "$role" --env-file .env --config runtime.example.json --author-base-url http://127.0.0.1:18083/v1

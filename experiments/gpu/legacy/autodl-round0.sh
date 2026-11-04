#!/usr/bin/env bash
set -euo pipefail
base=/root/autodl-tmp/example2skill
role=${1:?author or executor required}
case "$role" in author|executor) ;; *) exit 2 ;; esac
# One-shot first iteration. All outputs refuse overwrite.
exec > "$base/logs/round0-$role.log" 2>&1
cd "$base/coordinator/experiments/gpu"
/root/miniconda3/bin/python run_unix_agent.py --config runtime.json --env-file .env \
    --episode "$base/episodes/round0-$role" --output "$base/agent-runs/round0-$role" \
    --author-base-url http://127.0.0.1:18083/v1

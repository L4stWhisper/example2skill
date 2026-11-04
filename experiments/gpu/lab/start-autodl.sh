#!/bin/bash
set -euo pipefail
umask 077
base=/root/autodl-tmp/example2skill
export PATH="$base/runtime/node-v24.21.0-linux-x64/bin:$base/runtime/dsh/node_modules/.bin:/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin"
export PYTHONPATH="$base/runtime/python"
exec >> "$base/logs/direct-loop.log" 2>&1
for attempt in $(seq 1 360); do
    if test -f "$base/direct-v1/setup/ready"; then break; fi
    sleep 10
done
test -f "$base/direct-v1/setup/ready"
cd "$base/direct-v1/bundle"
exec python loop.py

#!/bin/bash
set -euo pipefail
umask 077
base=/root/autodl-tmp/example2skill
exec /root/miniconda3/bin/python "$base/direct-v1/setup/monitor.py" --base "$base/direct-v1" --watch >> "$base/logs/monitor.jsonl" 2>&1

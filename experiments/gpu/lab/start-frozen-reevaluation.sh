#!/bin/bash
set -euo pipefail
umask 077
base=/root/autodl-tmp/example2skill
export PATH="$base/runtime/node-v24.21.0-linux-x64/bin:$base/runtime/dsh/node_modules/.bin:/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin"
export PYTHONPATH="$base/runtime/python"
exec /root/miniconda3/bin/python "$base/direct-v1/setup/reevaluate_histogram_frozen.py" >> "$base/direct-v1/controls/histogram-frozen-reevaluation-v1/coordinator.log" 2>&1

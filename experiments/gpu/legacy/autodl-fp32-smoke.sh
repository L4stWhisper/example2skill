#!/usr/bin/env bash
# Diagnostic environment variant, never a formal Skill/Agent result.
set -euo pipefail
base=/root/autodl-tmp/example2skill
exec > "$base/logs/fp32-smoke.log" 2>&1
export NVIDIA_TF32_OVERRIDE=0
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin
export PYTHONPATH="$base/runtime/python"
export XDG_CACHE_HOME="$base/cache"
cd "$base/round0-infrastructure-smoke"
python -m gpustat --json > "$base/logs/gpu-before-fp32-smoke.json"
python -c 'import json,sys; g=json.load(open(sys.argv[1]))["gpus"][0]; assert g["memory.used"] < g["memory.total"] and not g.get("processes"), "GPU occupied"' "$base/logs/gpu-before-fp32-smoke.json"
python tools/bench.py --episode . --submission ref/conv2d_py/submission.py --repeat 1 --output results/starter-fp32-smoke.json

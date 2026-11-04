#!/usr/bin/env bash
set -euo pipefail
base=/root/autodl-tmp/example2skill
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin
export PYTHONPATH="$base/runtime/python"
export XDG_CACHE_HOME="$base/cache"
export TORCH_EXTENSIONS_DIR="$base/cache/torch-extensions"
export TRITON_CACHE_DIR="$base/cache/triton"
cd "$base/round0-infrastructure-smoke"
python -m gpustat --json > "$base/logs/gpu-before-smoke.json"
python -c 'import json,sys; g=json.load(open(sys.argv[1]))["gpus"][0]; assert g["memory.used"] < g["memory.total"] and not g.get("processes"), "GPU occupied"' "$base/logs/gpu-before-smoke.json"
python tools/bench.py --episode . --submission ref/conv2d_py/submission.py --repeat 1 --output results/starter-smoke.json

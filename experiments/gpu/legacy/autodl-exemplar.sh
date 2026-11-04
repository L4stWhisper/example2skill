#!/usr/bin/env bash
set -euo pipefail
base=/root/autodl-tmp/example2skill
exec > "$base/logs/round0-exemplar.log" 2>&1
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin
export PYTHONPATH="$base/runtime/python"
export XDG_CACHE_HOME="$base/coordinator/evaluator-cache"
export TORCH_EXTENSIONS_DIR="$base/coordinator/evaluator-cache/torch"
export TRITON_CACHE_DIR="$base/coordinator/evaluator-cache/triton"
cd "$base/coordinator/round0-exemplar-evaluation"
python -m gpustat --json > gpu-before.json
python -c 'import json; g=json.load(open("gpu-before.json"))["gpus"][0]; assert g["memory.used"] < g["memory.total"] and not g.get("processes"), "GPU occupied"'
python tools/bench.py --episode . --submission exemplar.py --repeat 3 --output results/exemplar.json

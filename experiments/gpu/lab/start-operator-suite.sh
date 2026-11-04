#!/bin/bash
set -euo pipefail
umask 077
runtime=/root/autodl-tmp/example2skill/runtime
suite=/root/autodl-tmp/example2skill/direct-v1/suites/additional-six-v1
export PATH="$runtime/ninja-1.13.2/bin:$runtime/node-v24.21.0-linux-x64/bin:$runtime/dsh/node_modules/.bin:/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin"
export PYTHONPATH="$runtime/python"
exec /root/miniconda3/bin/python "$suite/operator_suite.py" >> "$suite/coordinator.log" 2>&1

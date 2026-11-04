#!/bin/bash
set -euo pipefail
umask 077
base=/root/autodl-tmp/example2skill
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin
mkdir -p "$base/runtime/python" "$base/runtime/downloads" "$base/cache/pip" "$base/cache/npm" "$base/logs"
exec >> "$base/logs/setup-executor.log" 2>&1
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends tmux acl curl xz-utils
python -m pip install --target "$base/runtime/python" --cache-dir "$base/cache/pip" gpustat PyYAML
python -m pip install --target "$base/runtime/ninja-1.13.2" --upgrade --cache-dir "$base/cache/pip" ninja==1.13.2
"$base/runtime/ninja-1.13.2/bin/ninja" --version
cd "$base/runtime/downloads"
curl -fL --retry 3 https://nodejs.org/dist/v24.21.0/SHASUMS256.txt -o SHASUMS256.txt
curl -fL --retry 3 https://nodejs.org/dist/v24.21.0/node-v24.21.0-linux-x64.tar.xz -o node-v24.21.0-linux-x64.tar.xz
awk '$2 == "node-v24.21.0-linux-x64.tar.xz"' SHASUMS256.txt | sha256sum -c -
tar -xJf node-v24.21.0-linux-x64.tar.xz -C "$base/runtime"
export PATH="$base/runtime/node-v24.21.0-linux-x64/bin:$PATH"
export npm_config_cache="$base/cache/npm"
npm install --prefix "$base/runtime/dsh" --save-exact @deepseek-ai/dsh@0.2.0-rc.2
# Runtime contains public software only; isolated roles must traverse/read it.
# Private model configuration lives outside this tree and keeps mode 0600.
chmod -R a+rX "$base/runtime"
export PYTHONPATH="$base/runtime/python"
python -c 'import torch,triton; print("torch",torch.__version__,"cuda",torch.version.cuda,"triton",triton.__version__)'
touch "$base/direct-v1/setup/executor-ready"

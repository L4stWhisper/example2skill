#!/bin/bash
set -euo pipefail
base=/root/autodl-tmp/example2skill
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin
mkdir -p "$base/runtime/python" "$base/runtime/downloads" "$base/cache/pip" "$base/cache/npm" "$base/logs"
exec >> "$base/logs/setup-direct.log" 2>&1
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
mkdir -p "$base/runtime/zcode-3.14.4"
cd "$base/runtime/zcode-3.14.4"
curl -fL --retry 3 https://cdn-zcode.z.ai/zcode/electron/releases/3.14.4/linux-x64/ZCode-3.14.4-linux-x64.AppImage -o ZCode.AppImage
sha256sum ZCode.AppImage > downloaded.sha256
chmod +x ZCode.AppImage
./ZCode.AppImage --appimage-extract > extract.log
chmod -R a+rX squashfs-root
touch "$base/direct-v1/setup/ready"

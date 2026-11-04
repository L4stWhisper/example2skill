#!/bin/bash
set -euo pipefail
umask 077
base=/root/autodl-tmp/example2skill
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin
if ! test -f "$base/direct-v1/setup/executor-ready"; then
    bash "$base/direct-v1/setup/setup-executor-autodl.sh"
fi
exec >> "$base/logs/setup-auc.log" 2>&1
python -m pip install --index-url https://pypi.org/simple --target "$base/runtime/python" --cache-dir "$base/cache/pip" matplotlib==3.10.3
mkdir -p "$base/runtime/zcode-3.14.4"
cd "$base/runtime/zcode-3.14.4"
curl -fL --retry 3 https://cdn-zcode.z.ai/zcode/electron/releases/3.14.4/linux-x64/ZCode-3.14.4-linux-x64.AppImage -o ZCode.AppImage
sha256sum ZCode.AppImage > downloaded.sha256
chmod +x ZCode.AppImage
./ZCode.AppImage --appimage-extract > extract.log
chmod -R a+rX "$base/runtime"
touch "$base/direct-v1/setup/auc-ready"

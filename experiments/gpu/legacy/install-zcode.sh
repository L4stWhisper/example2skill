#!/usr/bin/env bash
set -euo pipefail
base=/root/autodl-tmp/example2skill
mkdir -p "$base/runtime/zcode-3.14.4"
exec > "$base/logs/install-zcode.log" 2>&1
cd "$base/runtime/zcode-3.14.4"
curl --fail --location --connect-timeout 20 --max-time 600 https://cdn-zcode.z.ai/zcode/electron/releases/3.14.4/linux-x64/ZCode-3.14.4-linux-x64.AppImage -o ZCode.AppImage
sha256sum ZCode.AppImage > downloaded.sha256
chmod +x ZCode.AppImage
./ZCode.AppImage --appimage-extract > extract.log
"$base/runtime/node-v24.21.0-linux-x64/bin/node" squashfs-root/resources/glm/zcode.cjs --help > cli-help.txt

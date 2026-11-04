#!/usr/bin/env bash
# Install official Node LTS + exact resolved DSH version to the AutoDL data disk.
set -euo pipefail
base=/root/autodl-tmp/example2skill
mkdir -p "$base/runtime/downloads" "$base/runtime/dsh" "$base/cache/npm"
cd "$base/runtime/downloads"
curl --fail --location --connect-timeout 20 --max-time 180 https://nodejs.org/dist/latest-v24.x/SHASUMS256.txt -o SHASUMS256.txt
archive=$(awk '$2 ~ /^node-v[0-9.]+-linux-x64.tar.xz$/ { print $2 }' SHASUMS256.txt)
test -n "$archive"
test "$(printf '%s\n' "$archive" | wc -l)" = 1
curl --fail --location --connect-timeout 20 --max-time 600 "https://nodejs.org/dist/latest-v24.x/$archive" -o "$archive"
awk -v archive="$archive" '$2 == archive' SHASUMS256.txt | sha256sum -c -
tar -xJf "$archive" -C "$base/runtime"
export PATH="$base/runtime/${archive%.tar.xz}/bin:/usr/bin:/bin"
export npm_config_cache="$base/cache/npm"
version=$(npm view @deepseek-ai/dsh version)
printf '%s\n' "$version" > "$base/runtime/dsh/requested-version.txt"
npm install --prefix "$base/runtime/dsh" --save-exact "@deepseek-ai/dsh@$version"
"$base/runtime/dsh/node_modules/.bin/dsh" --version > "$base/runtime/dsh/installed-version.txt"
# Help only: no API call, no inherited model state.
DSH_HOME="$base/runtime/dsh/help-only-home" "$base/runtime/dsh/node_modules/.bin/dsh" --profile headless --help > "$base/runtime/dsh/headless-help.txt"
printf '%s\n' "$PATH" > "$base/runtime/dsh/runtime-path.txt"

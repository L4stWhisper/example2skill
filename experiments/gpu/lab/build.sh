#!/bin/bash
set -euo pipefail
base=/data/sunjh/example2skill/lab-direct-v1
exec >> "$base/logs/build.log" 2>&1
docker build --network host -t e2s-lab-runtime:v1 "$base/setup"
docker image inspect e2s-lab-runtime:v1 --format '{{.Id}}' > "$base/setup/image-id.txt"

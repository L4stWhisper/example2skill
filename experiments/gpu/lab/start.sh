#!/bin/bash
set -euo pipefail
umask 077
base=/data/sunjh/example2skill/lab-direct-v1
exec > "$base/logs/loop.log" 2>&1
# An explicit build-complete marker prevents races with image assembly.
for attempt in $(seq 1 360); do
    if test -s "$base/setup/image-id.txt"; then break; fi
    sleep 10
done
test -s "$base/setup/image-id.txt"
# Include any final setup fixes after the in-flight first build; layers are cached.
docker build --network host -t e2s-lab-runtime:v1 "$base/setup"
docker image inspect e2s-lab-runtime:v1 --format '{{.Id}}' > "$base/setup/image-id.txt"
cd "$base/bundle"
exec python3 loop.py

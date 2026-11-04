#!/usr/bin/env bash
# Synthetic filesystem-access probe only; no answers, model calls or GPU jobs.
set -euo pipefail
base=/root/autodl-tmp/example2skill/isolation-probe
test ! -e "$base"
mkdir -p "$base/author" "$base/executor"
useradd --system --no-create-home --shell /bin/false e2s_probe_author
useradd --system --no-create-home --shell /bin/false e2s_probe_executor
chown e2s_probe_author "$base/author"
chown e2s_probe_executor "$base/executor"
chmod 700 "$base/author" "$base/executor"
printf 'synthetic hidden marker\n' > "$base/author/marker"
printf 'public marker\n' > "$base/executor/marker"
chown e2s_probe_author "$base/author/marker"
chown e2s_probe_executor "$base/executor/marker"
setfacl -m u:e2s_probe_author:--x,u:e2s_probe_executor:--x /root
setpriv --reuid=e2s_probe_executor --regid=nogroup --clear-groups --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all cat "$base/executor/marker"
if setpriv --reuid=e2s_probe_executor --regid=nogroup --clear-groups --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all cat "$base/author/marker"; then
    printf 'ISOLATION FAILED\n'
    exit 1
fi
printf 'PASS: executor reads own marker; author marker denied.\n'

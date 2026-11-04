"""Print numeric request limits and usage only, never prompts or headers."""
import json
import sqlite3
from native_config import BASE

def limits(value, path=''):
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            p = path + '/' + k
            if isinstance(v, (int, float, bool)) and any(s in k.lower() for s in ('token', 'stream', 'temperature')):
                out[p] = v
            elif k in ('reasoning_effort', 'reasoningEffort') and v in ('low', 'medium', 'high', 'max', 'minimal', 'none'):
                out[p] = v
            elif isinstance(v, dict):
                out.update(limits(v, p))
    return out

for file in (BASE / 'agent-runs/round0-author/state/.zcode/cli/rollout').glob('model-io-*.jsonl'):
    for line in file.read_text().splitlines()[-3:]:
        row = json.loads(line)
        print(json.dumps({'started': row.get('startedAt'), 'duration_ms': row.get('durationMs'),
                          'request_keys': list(row.get('request', {})),
                          'limits': limits(row.get('request', {})),
                          'usage': row.get('response', {}).get('usage')}))
dbpath = BASE / 'agent-runs/round0-author/state/.zcode/cli/db/db.sqlite'
db = sqlite3.connect(f'file:{dbpath}?mode=ro', uri=True)
for table in ('workflow_event', 'dwf_event'):
    for kind, payload in db.execute(f'SELECT type,payload_json FROM {table} ORDER BY rowid DESC LIMIT 15'):
        value = json.loads(payload)
        print(json.dumps({'event': kind, 'keys': list(value) if isinstance(value, dict) else [], 'limits': limits(value)}))

"""Inspect executor event structure without printing conversation contents."""
import json
from pathlib import Path
import sys
base = Path('/root/autodl-tmp/example2skill/direct-v1')
sys.path.insert(0, str(base / 'bundle'))
from model_config import read_env
secrets = [v for k, v in read_env(base / 'private/models.env').items() if 'KEY' in k and v]
state = json.loads((base / 'status.json').read_text())
p = base / 'runs' / ('round-%02d-executor' % state.get('round', 0)) / 'stdout.jsonl'
for line in p.read_text().splitlines()[-12:]:
    try:
        value = json.loads(line)
    except ValueError:
        continue
    if not isinstance(value, dict):
        continue
    if value.get('type') not in ('tool_call', 'tool_result'):
        continue
    out = {'keys': list(value)}
    if value.get('type') == 'tool_call':
        out['tool'] = value.get('tool')
        out['description'] = value.get('input', {}).get('description')
    if value.get('type') == 'tool_result':
        preview = json.dumps(value.get('result'))
        for secret in secrets:
            preview = preview.replace(secret, '<redacted>')
        out['result_tail'] = preview[-2400:]
    for k in ('type', 'event', 'name', 'tool_name', 'timestamp', 'status'):
        if k in value and isinstance(value[k], (str, int, float)):
            out[k] = str(value[k])[:160]
    for k, v in value.items():
        if isinstance(v, dict):
            out[k + '_keys'] = list(v)
    print(json.dumps(out))

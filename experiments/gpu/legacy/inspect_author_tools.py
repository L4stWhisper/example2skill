"""Inspect only recent tool names/short arguments, with credential redaction."""
import json
from model_config import read_env
from native_config import BASE

values = read_env(BASE / 'coordinator/experiments/gpu/.env')
secrets = [v for k, v in values.items() if 'KEY' in k and v]


def tools(value, found):
    if isinstance(value, dict):
        if value.get('type') == 'tool_use':
            found.append({'name': value.get('name'), 'input': value.get('input')})
        for item in value.values():
            tools(item, found)
    elif isinstance(value, list):
        for item in value:
            tools(item, found)


for path in (BASE / 'agent-runs/round0-author/state/.zcode/cli/rollout').glob('model-io-*.jsonl'):
    for line in path.read_text().splitlines()[-3:]:
        row = json.loads(line)
        calls = row.get('response', {}).get('toolCalls', [])
        tools(row.get('response'), calls)
        text = json.dumps({'completedAt': row.get('completedAt'), 'durationMs': row.get('durationMs'),
                           'response_keys': list(row.get('response', {})), 'tools': calls}, ensure_ascii=False)
        for secret in secrets:
            text = text.replace(secret, '<redacted>')
        print(text[:2500])

for path in (BASE / 'agent-runs/round0-author/state/.zcode/cli/log').glob('*.jsonl'):
    lines = path.read_text().splitlines()
    print('runtime_log_lines', len(lines))
    for line in lines[-8:]:
        for secret in secrets:
            line = line.replace(secret, '<redacted>')
        print(line[:1600])

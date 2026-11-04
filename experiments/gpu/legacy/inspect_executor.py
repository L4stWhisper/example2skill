"""Inspect bounded executor progress and score metadata with secret redaction."""
import json
from native_config import BASE
from model_config import read_env

values = read_env(BASE / 'coordinator/experiments/gpu/.env')
secrets = [v for k, v in values.items() if 'KEY' in k and v]
run = BASE / 'agent-runs/round0-executor'
for name in ('receipt.json', 'stdout.jsonl', 'stderr.log'):
    p = run / name
    if not p.exists():
        continue
    data = p.read_text(errors='replace')
    for secret in secrets:
        data = data.replace(secret, '<redacted>')
    print(name, 'bytes', p.stat().st_size)
    if name == 'stdout.jsonl':
        for line in data.splitlines()[-12:]:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('type') == 'thinking':
                print(json.dumps({'type': 'thinking', 'characters': len(event.get('text', ''))}))
            elif event.get('type') == 'tool_result':
                print(json.dumps({k: event[k] for k in event if k not in ('output', 'content', 'result')})[:400])
            else:
                print(json.dumps(event, ensure_ascii=False)[:600])
    else:
        print(data[-2000:])
episode = BASE / 'episodes/round0-executor'
print('submission_exists', (episode / 'submission.py').is_file())
for p in sorted((episode / 'results').glob('*.json')):
    try:
        v = json.loads(p.read_text())
        print(json.dumps({'report': p.name, **{k: v.get(k) for k in ('status', 'median_us', 'samples_us', 'error')}}))
    except (OSError, ValueError):
        pass

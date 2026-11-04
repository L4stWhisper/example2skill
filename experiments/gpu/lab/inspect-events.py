"""Print structural event metadata only; excludes prompts and model reasoning."""
import json
from pathlib import Path
base = Path('/root/autodl-tmp/example2skill/direct-v1')
state = json.loads((base / 'status.json').read_text())
role = state['phase']
root = base / 'runs' / ('round-%02d-%s' % (state.get('round', 0), role)) / 'state/.zcode/cli'
for p in root.rglob('*.jsonl'):
    print(p.name)
    for line in p.read_text().splitlines()[-4:]:
        try:
            v = json.loads(line)
        except ValueError:
            continue
        if not isinstance(v, dict):
            continue
        out = {}
        if v.get('type') == 'model_io':
            body = v.get('request', {}).get('body', {})
            response = v.get('response', {})
            print(json.dumps({'model': v.get('model'), 'durationMs': v.get('durationMs'),
                              'completedAt': v.get('completedAt'),
                              'finishReason': response.get('finishReason'),
                              'tools': [{k: call.get(k) for k in ('toolName', 'name')}
                                        for call in response.get('toolCalls', []) if isinstance(call, dict)],
                              'usage': response.get('usage'),
                              'settings': {k: body.get(k) for k in ('max_tokens', 'max_completion_tokens', 'reasoning_effort')}
                              if isinstance(body, dict) else {}}))
            continue
        for k in ('type', 'event', 'level', 'timestamp', 'time', 'name'):
            if k in v and isinstance(v[k], (str, int, float)):
                out[k] = str(v[k])[:160]
        context = v.get('context', {})
        out['context'] = {k: context.get(k) for k in ('toolName', 'iteration', 'modelId', 'toolCallCount') if k in context}
        print(json.dumps(out))

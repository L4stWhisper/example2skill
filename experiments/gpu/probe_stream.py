"""Bounded OpenAI SSE tool probe; print metadata only."""
import argparse
import json
import time
import urllib.request
import urllib.error
from model_config import read_env

p = argparse.ArgumentParser()
p.add_argument('--env-file', required=True)
p.add_argument('--base-url')
a = p.parse_args()
v = read_env(a.env_file)
body = {'model': v['E2S_AUTHOR_MODEL'], 'max_tokens': 1024, 'stream': True,
        'messages': [{'role': 'user', 'content': 'Call report_ok with ok=true.'}],
        'tools': [{'type': 'function', 'function': {'name': 'report_ok',
                   'parameters': {'type': 'object', 'properties': {'ok': {'type': 'boolean'}},
                                  'required': ['ok']}}}], 'tool_choice': 'required'}
request = urllib.request.Request((a.base_url or v['E2S_AUTHOR_BASE_URL']).rstrip('/') + '/chat/completions',
    data=json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + v['E2S_AUTHOR_API_KEY'],
                                           'Content-Type': 'application/json'})
start = time.monotonic()
result = {'max_tokens': 1024, 'protocol': 'openai-chat', 'stream': True}
try:
    calls = {}
    with urllib.request.urlopen(request, timeout=45) as response:
        result['status'] = response.status
        for line in response:
            if time.monotonic() - start > 60:
                raise TimeoutError()
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                result['done'] = True
                break
            row = json.loads(data)
            result['served_model'] = row.get('model', result.get('served_model'))
            for choice in row.get('choices', []):
                for call in choice.get('delta', {}).get('tool_calls', []):
                    item = calls.setdefault(call['index'], {'name': '', 'arguments': ''})
                    for k in item:
                        item[k] += call.get('function', {}).get(k, '')
    result['tool_call_valid'] = any(c['name'] == 'report_ok' and json.loads(c['arguments']) == {'ok': True} for c in calls.values())
except urllib.error.HTTPError as exc:
    result['status'] = exc.code
except Exception as exc:
    result['error_type'] = type(exc).__name__
result['wall_seconds'] = round(time.monotonic() - start, 2)
print(json.dumps(result))

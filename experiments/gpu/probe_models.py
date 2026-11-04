"""Small authorized connection probes; never print credentials or response bodies."""
import argparse
import json
import urllib.request
import urllib.error
from urllib.parse import urlsplit
from model_config import read_env


def probe(base, key, model, protocol):
    parsed = urlsplit(base)
    if parsed.scheme not in ('http', 'https') or parsed.username or parsed.password or parsed.query:
        raise ValueError('Expected an HTTP(S) API base URL without credentials/query')
    if protocol == 'anthropic':
        endpoint = base.rstrip('/') + '/messages'
        headers = {'x-api-key': key, 'anthropic-version': '2023-06-01'}
    else:
        endpoint = base.rstrip('/') + '/chat/completions'
        headers = {'Authorization': 'Bearer ' + key}
    payload = {'model': model, 'messages': [{'role': 'user', 'content': 'Reply OK.'}],
               'max_tokens': 64}
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                                 headers={**headers, 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=45) as response:
            result = json.load(response)
            return {'status': response.status, 'served_model': result.get('model'),
                    'response_type': result.get('type', result.get('object')),
                    'usage': result.get('usage')}
    except urllib.error.HTTPError as exc:
        return {'status': exc.code, 'error': 'HTTP error (body omitted)'}
    except (urllib.error.URLError, TimeoutError):
        return {'status': 'connection_failed', 'error': 'Connection unavailable or timed out'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--env-file', required=True)
    p.add_argument('--role', choices=['author', 'executor'], required=True)
    p.add_argument('--protocol', choices=['anthropic', 'openai-chat'], default='openai-chat')
    p.add_argument('--base-url', help='Optional private transport override, e.g. an SSH forward')
    a = p.parse_args()
    env = read_env(a.env_file)
    if a.role == 'author':
        args = [env['E2S_AUTHOR_BASE_URL'], env['E2S_AUTHOR_API_KEY'], env['E2S_AUTHOR_MODEL']]
    else:
        args = [env['DEEPSEEK_BASE_URL'], env['DEEPSEEK_API_KEY'], env['E2S_EXECUTOR_MODEL']]
    if a.base_url:
        args[0] = a.base_url
    print(json.dumps({'role': a.role, 'protocol': a.protocol,
                      **probe(*args, a.protocol)}, ensure_ascii=False))

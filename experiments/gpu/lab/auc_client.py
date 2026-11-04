"""Executor-facing bench interface; the coordinator owns evaluation and time."""
import argparse
import json
from pathlib import Path
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    root = args.episode.resolve()
    source = args.submission.resolve()
    if not source.is_relative_to(root) or args.repeat != 1 or args.device != '0':
        raise ValueError('Use one full evaluation on GPU 0 and a candidate inside the episode')
    endpoint = json.loads((root / 'tools/auc-endpoint.json').read_text())['url']
    payload = json.dumps({'submission': source.relative_to(root).as_posix()}).encode()
    request = urllib.request.Request(endpoint, data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=3700) as response:
        result = json.load(response)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2)
    print(json.dumps({k: result.get(k) for k in ('status', 'median_us', 'attempt_id', 'completed_s')}))
    return 0 if result.get('status') == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

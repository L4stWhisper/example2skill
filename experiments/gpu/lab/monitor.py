"""Read-only experiment observer; never edits candidates, Skills or loop state."""
import argparse
import json
from pathlib import Path
import time


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def snapshot(base):
    now = time.time()
    state = read(base / 'status.json') or {}
    result = {'observed_at': now, 'state': state,
              'phase_age_seconds': round(now - state.get('updated_at', now))}
    controls = read(base / 'controls.json')
    if controls:
        result['controls'] = {k: {f: v.get(f) for f in ('status', 'median_us', 'samples_us')}
                              for k, v in controls.items()}
    active = []
    for folder in sorted((base / 'runs').glob('*')):
        launch = read(folder / 'launch.json')
        receipt = read(folder / 'receipt.json')
        if launch and not receipt:
            item = {'run': folder.name, 'age_seconds': round(now - launch['started_at'])}
            for name in ('stdout.jsonl', 'stderr.log'):
                p = folder / name
                if p.exists():
                    item[name] = {'bytes': p.stat().st_size,
                                  'idle_seconds': round(now - p.stat().st_mtime)}
            item['native_activity'] = [
                {'file': str(p.relative_to(folder / 'state')), 'bytes': p.stat().st_size,
                 'idle_seconds': round(now - p.stat().st_mtime)}
                for p in (folder / 'state/.zcode/cli').rglob('*')
                if p.is_file() and p.suffix in ('.jsonl', '.sqlite', '.sqlite-wal')]
            active.append(item)
    result['active'] = active
    result['outputs'] = [str(p.relative_to(base)) for p in (base / 'rounds').glob('round-*/author/generated/**/*.md')]
    result['best'] = read(base / 'best.json')
    results = []
    for p in (base / 'rounds').glob('round-*/executor/results/*.json'):
        value = read(p)
        if isinstance(value, dict):
            results.append({'file': str(p.relative_to(base)),
                            **{k: value.get(k) for k in ('status', 'median_us', 'samples_us')},
                            'mtime': p.stat().st_mtime})
    result['executor_measurements'] = sorted(results, key=lambda r: r['mtime'])[-8:]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        value = snapshot(args.base)
        print(json.dumps(value), flush=True)
        if not args.watch or value['state'].get('phase') in (
                'blocked', 'training_target_met', 'round_limit_reached', 'controls_completed'):
            break
        time.sleep(30)

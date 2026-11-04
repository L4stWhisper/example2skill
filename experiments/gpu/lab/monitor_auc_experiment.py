"""Read-only 15-minute observer; never exports private logs or edits experiments."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def snapshot(root):
    now = time.time()
    state = read(root / 'status.json') or {}
    policy = read(root / 'protocol-freeze.json') or {}
    phases = {'training_author', 'training_executor', 'test_executor', 'completed', 'blocked_or_failed'}
    phase = state.get('phase')
    value = {'observed_at': now, 'phase': phase if phase in phases else 'unknown',
             'round': state.get('round') if type(state.get('round')) is int else None,
             'task': state.get('task') if state.get('task') in policy.get('test_tasks', []) else None,
             'episodes': [], 'alerts': []}
    if phase == 'blocked_or_failed':
        value['alerts'].append('coordinator_stopped_with_failure')
    episodes = [(f'train_round_{i+1}', root / 'training' / f'round-{i:02d}')
                for i in range(policy.get('rounds', 3))]
    episodes += [(name, root / 'tests' / name) for name in policy.get('test_tasks', [])]
    for label, folder in episodes:
        execution = folder / 'execution' if label.startswith('train_') else folder
        if not folder.exists():
            continue
        item = {'name': label}
        skill = folder / 'author/generated/gpu-kernel-opt' if label.startswith('train_') else root / 'frozen-skill/gpu-kernel-opt'
        item['skill_markdown_files'] = sum(1 for p in skill.rglob('*.md') if p.is_file())
        for role, run in [('author', folder / 'runs/author'), ('executor', execution / 'runs/executor')]:
            launch, receipt = read(run / 'launch.json'), read(run / 'receipt.json')
            if not launch:
                continue
            r = {'status': 'running' if receipt is None else receipt.get('status')}
            if number(launch.get('started_at')):
                r['elapsed_wall_s'] = max(0, now - launch['started_at'])
            if receipt is None and type(launch.get('uid')) is int:
                proc = subprocess.run(['/usr/bin/ps', '-u', str(launch['uid']), '-o', 'pid='],
                                      capture_output=True, text=True, timeout=10)
                r['process_count'] = len(proc.stdout.split())
                if r['process_count'] == 0:
                    value['alerts'].append(label + ':' + role + ':no_live_process')
            for name in ('stdout.jsonl', 'stderr.log'):
                p = run / name
                if p.exists():
                    r[name + '_bytes'] = p.stat().st_size
            item[role] = r
        clock = read(execution / 'budget-clock.json')
        if clock and number(clock.get('monotonic_start')):
            item['executor_budget_elapsed_s'] = min(3600, max(0, time.monotonic() - clock['monotonic_start']))
        metrics = read(execution / 'auc/auc.json')
        result = read(execution / 'result.json')
        if isinstance(metrics, dict):
            for name in ('baseline_s', 'final_best_latency_s', 'first_improvement_s'):
                if number(metrics.get(name)):
                    item[name] = metrics[name]
            item['scored_attempt_count'] = len(metrics.get('attempts', []))
        if isinstance(result, dict):
            item['finished'] = True
            item['normalized_auc'] = result.get('auc', {}).get('normalized_auc')
            item['final_auc_s2'] = result.get('auc', {}).get('auc_s2')
            item['accepted_final_latency_s'] = result.get('accepted_final_latency_s')
            if result.get('final_acceptance_error'):
                value['alerts'].append(label + ':independent_acceptance_failed')
        value['episodes'].append(item)
    return value


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.chmod(0o600)
    temporary.replace(path)


def main():
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--interval', type=int, default=900)
    args = p.parse_args()
    if args.interval < 1:
        raise ValueError('Positive interval required')
    root = args.root.resolve(strict=True)
    monitor = root / 'monitor'
    monitor.mkdir(mode=0o700, exist_ok=True)
    with (monitor / 'observer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        due = time.monotonic()
        while True:
            value = snapshot(root)
            value['interval_s'] = args.interval
            save(monitor / 'latest.json', value)
            with (monitor / 'history.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(value) + '\n')
            save(monitor / 'alerts.json', {'observed_at': value['observed_at'], 'alerts': value['alerts']})
            if value['phase'] in ('completed', 'blocked_or_failed'):
                break
            due += args.interval
            time.sleep(max(0, due - time.monotonic()))


if __name__ == '__main__':
    main()

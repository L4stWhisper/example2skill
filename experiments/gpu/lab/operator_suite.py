"""Run six isolated optimization episodes sequentially and export accepted code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def digest(path):
    if path.is_symlink():
        raise ValueError('Symlink forbidden: ' + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bundle(root, policy):
    for name, expected in {**policy['input_files'], **policy['runner_files']}.items():
        path = root / name
        if digest(path) != expected:
            raise ValueError('Frozen suite input changed: ' + name)


def claim_executor(path):
    """Never automatically start another model session for a claimed task."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as file:
        json.dump({'started_at': time.time(), 'executor_sessions_max': 1}, file)


def freeze_submission(work, path, save):
    value = {'submission_sha256': digest(work / 'submission.py'),
             'frozen_at': time.time(), 'agent_finished': True}
    if path.exists():
        existing = json.loads(path.read_text())
        if existing['submission_sha256'] != value['submission_sha256']:
            raise ValueError('Submission changed after executor exit')
        return existing
    save(path, value)
    return value


def run_task(root, task_id, policy, loop, state):
    task = root / 'tasks' / task_id
    task.mkdir(parents=True, exist_ok=True)
    result_path = task / 'result.json'
    if result_path.exists():
        return json.loads(result_path.read_text())
    for part in ('reference', 'executor'):
        work = task / part
        if not work.exists():
            shutil.copytree(root / 'inputs' / task_id / part, work)
    state(task_id, 'reference')
    reference = loop.evaluate(task / 'reference', task / 'runs/reference')
    # Preserve a failed public control, but still allow optimization of the task.
    # An infrastructure exception stops this task instead of inventing a score.
    loop.save(task / 'reference-result.json', reference)
    work = task / 'executor'
    claim = task / 'executor-attempt.json'
    receipt_path = task / 'runs/executor/receipt.json'
    if claim.exists():
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        if receipt.get('status') != 'completed' or receipt.get('cleanup_rc') != 0:
            raise RuntimeError('Prior executor attempt cannot be automatically restarted')
    else:
        loop.bench.verify_inputs(work, json.loads((work / 'episode.json').read_text()))
        state(task_id, 'executor')
        claim_executor(claim)
        loop.container('executor', work, task / 'runs/executor',
                       ['dsh', '--profile', 'headless', '--json'],
                       prompt='Read TASK.md, task-input.md and the frozen task-skill/SKILL.md. '
                              'Optimize the assigned task thoroughly, measure candidates, '
                              'and deliver submission.py with report.md.\n',
                       gpu=True, seconds=policy['executor_seconds'])
    loop.bench.verify_inputs(work, json.loads((work / 'episode.json').read_text()))
    frozen = freeze_submission(work, task / 'submission-freeze.json', loop.save)
    state(task_id, 'final_acceptance')
    score = loop.evaluate(work, task / 'runs/evaluation')
    if digest(work / 'submission.py') != frozen['submission_sha256']:
        raise ValueError('Final acceptance changed the submitted code')
    receipt = json.loads(receipt_path.read_text())
    result = {
        'task_id': task_id, 'status': score['status'],
        'reference': reference, 'candidate': score,
        'submission_sha256': frozen['submission_sha256'],
        'speedup_vs_reference': reference['median_us'] / score['median_us']
            if reference['status'] == score['status'] == 'passed' else None,
        'executor_wall_seconds': receipt['wall_seconds'],
        'skill_files': policy['skill_files'], 'feedback_to_training': False,
        'final_repeats': policy['final_repeats'],
        'evaluation_visibility': policy['evaluation_visibility'],
    }
    if score['status'] == 'passed':
        destination = root / 'solutions' / task_id
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / 'submission.py', destination / 'submission.py')
        if (work / 'report.md').is_file() and not (work / 'report.md').is_symlink():
            shutil.copyfile(work / 'report.md', destination / 'report.md')
        loop.save(destination / 'evaluation.json', score)
        loop.save(destination / 'reference.json', reference)
        loop.save(destination / 'delivery.json', {
            'task_id': task_id, 'submission_sha256': frozen['submission_sha256'],
            'status': score['status'], 'median_us': score['median_us'],
            'speedup_vs_reference': result['speedup_vs_reference'],
            'gpu_uuid': loop.C['gpu_uuid'], 'executor_wall_seconds': receipt['wall_seconds'],
            'skill_files': policy['skill_files'],
        })
    loop.save(result_path, result)
    state(task_id, 'completed' if score['status'] == 'passed' else 'correctness_failed')
    return result


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    if os.geteuid() != 0 or not os.environ.get('TMUX'):
        raise RuntimeError('Run coordinator as root under tmux; agents drop privileges')
    os.umask(0o077)
    policy = json.loads((root / 'protocol-freeze.json').read_text())
    if root != Path(policy['server_output']):
        raise RuntimeError('Unexpected suite deployment directory')
    verify_bundle(root, policy)
    base = Path(policy['training_base'])
    sys.path.insert(0, str(base / 'bundle'))
    import loop
    lock = (base / 'loop.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if loop.BASE != base or loop.C.get('engine') != 'unix':
        raise RuntimeError('Wrong native runtime')
    runtime = json.loads((root / 'runtime-config.json').read_text())
    if runtime['gpu_index'] != 0 or not runtime['gpu_uuid'].startswith('GPU-'):
        raise RuntimeError('Invalid physical GPU pin')
    loop.C = dict(loop.C, gpu_index=runtime['gpu_index'], gpu_uuid=runtime['gpu_uuid'],
                  repeats=policy['final_repeats'], evaluation_seconds=policy['evaluation_seconds'])
    if policy['reference_repeats'] != policy['final_repeats']:
        raise RuntimeError('Controls and final code must use the same repeat count')
    statuses = {}
    status_path = root / 'status.json'
    if status_path.exists():
        statuses = json.loads(status_path.read_text()).get('tasks', {})

    def state(task_id, phase, **details):
        statuses[task_id] = dict(phase=phase, updated_at=time.time(), **details)
        loop.save(status_path, {'suite_id': policy['suite_id'], 'phase': 'running',
                  'active_task': task_id, 'tasks': statuses, 'updated_at': time.time(),
                  'author_enabled': False, 'feedback_to_training': False})

    results = {}
    for task_id in policy['tasks']:
        try:
            results[task_id] = run_task(root, task_id, policy, loop, state)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            state(task_id, 'failed', error=error, automatic_executor_retry=False)
            results[task_id] = {'task_id': task_id, 'status': 'failed', 'error': error}
            loop.save(root / 'tasks' / task_id / 'failure.json', results[task_id])
            print(error, flush=True)
    passed = sum(value.get('status') == 'passed' for value in results.values())
    loop.save(root / 'results.json', {'suite_id': policy['suite_id'], 'tasks': results,
              'passed': passed, 'total': len(policy['tasks']), 'skill_files': policy['skill_files'],
              'gpu': runtime, 'author_enabled': False, 'feedback_to_training': False})
    loop.save(status_path, {'suite_id': policy['suite_id'],
              'phase': 'completed' if passed == len(policy['tasks']) else 'completed_with_failures',
              'active_task': None, 'tasks': statuses, 'updated_at': time.time(),
              'passed': passed, 'total': len(policy['tasks']), 'feedback_to_training': False})


if __name__ == '__main__':
    main()

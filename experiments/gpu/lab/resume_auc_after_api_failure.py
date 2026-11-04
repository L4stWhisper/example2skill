"""Explicit recovery of round-one API failure; preserve frozen inputs and audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def check_failed_execution(execution):
    receipt = json.loads((execution / 'runs/executor/receipt.json').read_text())
    if receipt.get('status') != 'failed' or receipt.get('cleanup_rc') != 0:
        raise RuntimeError('Recovery requires a clean failed executor')
    events = execution / 'auc/events.json'
    if events.exists() and json.loads(events.read_text()):
        raise RuntimeError('Cannot reset an episode containing scored attempts')
    if (execution / 'result.json').exists():
        raise RuntimeError('Cannot restart a completed episode')
    if receipt.get('active_wall_seconds', 3600) > 30:
        raise RuntimeError('This recovery is restricted to immediate API startup failure')
    logs = execution / 'runs/executor'
    text = '\n'.join((logs / n).read_text(errors='replace') for n in ('stdout.jsonl', 'stderr.log')).lower()
    if 'insufficient balance' not in text and 'insufficient_balance' not in text:
        raise RuntimeError('Not the expected API balance failure')
    return receipt


def main(root):
    import fcntl
    root = root.resolve(strict=True)
    if os.geteuid() != 0 or not os.environ.get('TMUX'):
        raise RuntimeError('Recovery must run in root coordinator tmux')
    os.umask(0o077)
    policy = json.loads((root / 'protocol-freeze.json').read_text())
    if policy['server_output'] != str(root) or not policy.get('require_full_window'):
        raise RuntimeError('Wrong recovery protocol')
    for name, digest in {**policy['input_files'], **policy['runner_files']}.items():
        p = root / name
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Frozen file changed: ' + name)
    sys.path.insert(0, str(root))
    import auc_runner as runner
    import loop
    from export_auc_results import export
    loop.BASE = Path(policy['training_base'])
    lock = (loop.BASE / 'loop.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    loop.C = dict(loop.C, **json.loads((root / 'runtime-config.json').read_text()),
                  repeats=1, evaluation_seconds=policy['evaluation_seconds'],
                  executor_forbidden_files=['private/models.env',
                    str((root / 'author-input/artifact/submission.py').relative_to(loop.BASE))])
    def state(phase, **kw):
        loop.save(root / 'status.json', dict(phase=phase, updated_at=time.time(), **kw))
    try:
        first = root / 'training/round-00'
        receipt = check_failed_execution(first / 'execution')
        if (root / 'results.json').exists() or (root / 'recovery.json').exists():
            raise RuntimeError('Recovery already claimed or results exist')
        author_receipt = json.loads((first / 'runs/author/receipt.json').read_text())
        if author_receipt['status'] != 'completed':
            raise RuntimeError('Author did not complete')
        freeze = json.loads((first / 'skill-freeze.json').read_text())
        if loop.skill_hashes(first / 'author/generated/gpu-kernel-opt') != freeze['files']:
            raise RuntimeError('Generated Skill changed before recovery')
        archive = first / 'execution-failed-api-01'
        if archive.exists():
            raise RuntimeError('Failure archive exists')
        loop.save(root / 'recovery.json', {'reason': 'API insufficient balance before any scored attempt',
                  'at': time.time(), 'failed_active_seconds': receipt.get('active_wall_seconds'),
                  'archive': str(archive.relative_to(root)), 'author_reused': True,
                  'new_clean_episode_budget_s': policy['executor_seconds'],
                  'frozen_protocol_unchanged': True})
        (first / 'execution').rename(archive)
        results = {'training': [], 'tests': []}
        previous = None
        for index in range(policy['rounds']):
            if index == 0:
                current = first
            else:
                state('training_author', round=index+1)
                current = runner.author_round(loop, root, policy, index, previous)
            state('training_executor', round=index+1)
            result = runner.execute(loop, root, policy, policy['training_task'], current / 'execution',
                current / 'author/generated/gpu-kernel-opt', first / 'author/executor-task.md')
            results['training'].append(result)
            loop.save(root / 'results.json', results)
            export(root)
            previous = current
        skill = root / 'frozen-skill/gpu-kernel-opt'
        runner.copy_new(previous / 'author/generated/gpu-kernel-opt', skill)
        hashes = loop.skill_hashes(skill)
        loop.save(root / 'frozen-skill/freeze.json', {'files': hashes,
                  'selected_round': policy['rounds'], 'frozen_before_test': time.time()})
        for task in policy['test_tasks']:
            state('test_executor', task=task)
            result = runner.execute(loop, root, policy, task, root / 'tests' / task, skill)
            if loop.skill_hashes(skill) != hashes:
                raise RuntimeError('Frozen Skill changed')
            results['tests'].append(result)
            loop.save(root / 'results.json', results)
            export(root)
        state('completed')
    except Exception as exc:
        state('blocked_or_failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root)

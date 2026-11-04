"""Single held-out episode. No author, retries, best-of-N or training feedback."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def verify_bundle(root, policy):
    for name, expected in policy['bundle_files'].items():
        path = root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen bundle changed: ' + name)


def verify_human_review(root, policy):
    path = root / 'human-review.json'
    if not path.is_file() or path.is_symlink():
        raise RuntimeError('Awaiting explicit user review of the frozen Skill')
    review = json.loads(path.read_text(encoding='utf-8'))
    if review.get('approved') is not True or review.get('skill_files') != policy['skill_files']:
        raise RuntimeError('Human review must approve this exact Skill version')


def main():
    import fcntl
    if os.geteuid() != 0 or not os.environ.get('TMUX'):
        raise RuntimeError('Run coordinator as root under tmux; native agents drop privileges')
    os.umask(0o077)
    root = Path(__file__).resolve().parent
    policy = json.loads((root / 'protocol-freeze.json').read_text())
    verify_human_review(root, policy)
    base = Path(policy['training_base'])
    sys.path.insert(0, str(base / 'bundle'))
    import loop
    lock = (base / 'loop.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if loop.BASE != base or loop.C.get('engine') != 'unix':
        raise RuntimeError('Wrong runtime base/engine')
    # AutoDL may assign a different physical card after a restart. Keep the
    # training configuration immutable and pin the held-out card independently.
    runtime = json.loads((root / 'runtime-config.json').read_text())
    if runtime['gpu_index'] != 0 or not runtime['gpu_uuid'].startswith('GPU-'):
        raise RuntimeError('Invalid held-out GPU configuration')
    loop.C = dict(loop.C, gpu_index=runtime['gpu_index'], gpu_uuid=runtime['gpu_uuid'])
    if loop.C['repeats'] != policy['final_repeats']:
        raise RuntimeError('Repeat policy changed')
    if root != Path(policy['server_output']):
        raise RuntimeError('Unexpected deployment path')
    if json.loads((base / 'status.json').read_text())['phase'] != 'training_target_met':
        raise RuntimeError('Training is not frozen')
    # Exclusive claim before any model call: rerunning cannot create another Agent.
    verify_bundle(root, policy)
    claim = root / 'attempt.json'
    with claim.open('x') as file:
        json.dump({'started_at': time.time(), 'executor_sessions_max': 1,
                   'config_sha256': loop.sha(base / 'bundle/config.json'),
                   'runner_sha256': loop.sha(Path(__file__)),
                   'heldout_runtime': runtime,
                   'runtime_files': {n: loop.sha(base / 'bundle' / n) for n in
                                     ('loop.py', 'native_backend.py', 'native_config.py', 'bench.py')}}, file, indent=2)
    def state(phase, **values):
        loop.save(root / 'status.json', {'phase': phase, 'updated_at': time.time(),
                                        'feedback_to_training': False, **values})
    try:
        state('reference')
        reference = loop.evaluate(root / 'reference', root / 'runs/reference')
        if reference['status'] != 'passed':
            raise RuntimeError('Public reference failed')
        state('executor')
        work = root / 'executor'
        loop.container('executor', work, root / 'runs/executor',
                       ['dsh', '--profile', 'headless', '--json'],
                       prompt='Read TASK.md and complete the assigned optimization task using the provided Skill.\n',
                       gpu=True, seconds=policy['executor_seconds'])
        loop.bench.verify_inputs(work, json.loads((work / 'episode.json').read_text()))
        state('evaluation')
        score = loop.evaluate(work, root / 'runs/evaluation')
        loop.save(root / 'result.json', {'reference': reference, 'candidate': score,
                    'speedup_vs_reference': reference['median_us'] / score['median_us']
                    if score['status'] == 'passed' else None,
                    'skill_files': policy['skill_files'], 'feedback_to_training': False})
        state('completed', candidate_status=score['status'])
    except Exception as exc:
        state('blocked', error=f'{type(exc).__name__}: {exc}', automatic_retry=False)
        raise


if __name__ == '__main__':
    main()

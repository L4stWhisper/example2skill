"""Wait for round-0 executor, independently score its final file, archive feedback.

No model prompts, meta-skill edits or held-out evaluation occur here.
Run coordinator as root under tmux on the experiment server.
"""
import json
import os
from pathlib import Path
import pwd
import subprocess
import time

from baseline import bench, feedback, pack, write
from model_config import read_env
from native_config import BASE


def main():
    if os.geteuid() != 0 or not os.environ.get('TMUX'):
        raise RuntimeError('Run coordinator as root under tmux')
    run = BASE / 'agent-runs/round0-executor'
    episode = BASE / 'episodes/round0-executor'
    author = BASE / 'episodes/round0-author'
    output = BASE / 'coordinator/round0-finalization'
    output.mkdir(mode=0o700)
    report = {'task': 'conv2d_v2', 'status': 'waiting_for_executor', 'histogram_used': False}
    try:
        deadline = time.monotonic() + 87000
        while not (run / 'receipt.json').exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('Executor receipt wait exceeded limit')
            time.sleep(10)
        receipt = json.loads((run / 'receipt.json').read_text())
        report['executor_receipt'] = receipt
        if not receipt['status'].startswith('harness_completed'):
            raise RuntimeError('Executor did not complete; preserve run for diagnosis')
        ep = json.loads((episode / 'episode.json').read_text())
        bench.verify_inputs(episode, ep)
        digest = pack.digest(episode / 'submission.py')
        if digest != receipt['outputs']['submission.py']:
            raise RuntimeError('Final submission differs from executor receipt')
        report['submission_sha256'] = digest
        config = json.loads((BASE / 'coordinator/experiments/gpu/runtime.json').read_text())
        home = run / 'state'
        identity = pwd.getpwuid(home.stat().st_uid)
        env = {'HOME': str(home), 'USER': identity.pw_name, 'LOGNAME': identity.pw_name,
               'PATH': config['runtime_path'], 'LANG': 'C.UTF-8',
               'PYTHONPATH': str(BASE / 'runtime/python'), 'CUDA_VISIBLE_DEVICES': '0',
               'XDG_CACHE_HOME': str(home / 'cache'), 'TRITON_CACHE_DIR': str(home / 'triton'),
               'TORCH_EXTENSIONS_DIR': str(home / 'torch')}
        gpu = subprocess.run(['/root/miniconda3/bin/python', '-m', 'gpustat', '--json'],
                             env=env, capture_output=True, text=True, check=True, timeout=20)
        (output / 'gpu-before.json').write_text(gpu.stdout)
        device = json.loads(gpu.stdout)['gpus'][0]
        if device['memory.used'] >= device['memory.total'] or device.get('processes'):
            raise RuntimeError('GPU occupied before independent final evaluation')
        evaluation = episode / 'results/coordinator-final.json'
        argv = ['setpriv', f'--reuid={identity.pw_uid}', f'--regid={identity.pw_gid}',
                '--clear-groups', '--no-new-privs', '--bounding-set=-all',
                '--inh-caps=-all', '--ambient-caps=-all',
                '/root/miniconda3/bin/python', str(episode / 'tools/bench.py'),
                '--episode', str(episode), '--submission', str(episode / 'submission.py'),
                '--repeat', '3', '--output', str(evaluation)]
        start = time.monotonic()
        try:
            with (output / 'evaluation.log').open('wb') as log:
                result = subprocess.run(argv, cwd=episode, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=3600)
        finally:
            subprocess.run(['pkill', '-KILL', '-u', str(identity.pw_uid)], check=False)
        report['evaluation_wall_seconds'] = time.monotonic() - start
        report['evaluation_rc'] = result.returncode
        bench.verify_inputs(episode, ep)
        if pack.digest(episode / 'submission.py') != digest:
            raise RuntimeError('Submission changed during independent evaluation')
        value = json.loads(evaluation.read_text())
        report['evaluation'] = {k: value.get(k) for k in ('status', 'median_us', 'samples_us', 'error')}
        feedback(author, episode, evaluation, output / 'training-feedback')
        # Preserve a redacted tool trajectory for author-only future analysis.
        values = read_env(BASE / 'coordinator/experiments/gpu/.env')
        secrets = [v for k, v in values.items() if 'KEY' in k and v]
        with (output / 'executor-tools.jsonl').open('w') as dest:
            for line in (run / 'stdout.jsonl').read_text().splitlines():
                event = json.loads(line)
                if event.get('type') == 'thinking':
                    continue
                for secret in secrets:
                    line = line.replace(secret, '<redacted>')
                dest.write(line + '\n')
        report['status'] = 'completed' if value['status'] == 'passed' else 'candidate_failed_evaluation'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        write(output / 'receipt.json', report)


if __name__ == '__main__':
    main()

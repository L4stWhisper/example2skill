#!/usr/bin/env python3
"""Run one configured harness in a disposable Docker container, on the GPU host."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from baseline import bench, pack, write


def command(config, role, episode, state, name):
    settings = config[role]
    if not settings.get('image') or not settings.get('argv'):
        raise ValueError(f'{role}: configure a pinned image and verified harness argv first')
    if settings.get('configuration_verified') is not True:
        raise ValueError('Verify provider/model configuration in the isolated image before running')
    if type(settings.get('budget_seconds')) is not int or not 0 < settings['budget_seconds'] <= 86400:
        raise ValueError('Budget must be in 1..86400 seconds')
    expected = {'author': ('Z-code', 'GLM-5.3'),
                'executor': ('DeepSeek Harness', 'DeepSeek-V4.1-Flash')}[role]
    if (settings.get('harness'), settings.get('requested_model')) != expected:
        raise ValueError('Unexpected harness/model for this experiment')
    args = ['docker', 'run', '--name', name, '--init', '-i',
            '--cap-drop=ALL', '--security-opt=no-new-privileges',
            '--workdir', '/workspace',
            '--mount', f'type=bind,source={episode},target=/workspace',
            '--mount', f'type=bind,source={state},target=/state',
            '--env', 'HOME=/state', '--env', 'DSH_HOME=/state/dsh',
            '--env', 'DSH_AGENTS_HOME=/state/agents',
            '--env', 'DSH_TELEMETRY_DISABLED=1',
            '--env', 'DSH_PERMISSION_MODE=danger-full-access',
            '--env', 'XDG_CACHE_HOME=/state/cache',
            '--env', 'TORCH_EXTENSIONS_DIR=/state/torch-extensions',
            '--env', 'TRITON_CACHE_DIR=/state/triton']
    if role == 'executor':
        device = config.get('gpu_device', '0')
        if not isinstance(device, str) or not device.isdigit():
            raise ValueError('gpu_device must be a single numeric index')
        args += ['--gpus', f'device={device}']
    for key in settings.get('credential_env', []):
        if not key.isidentifier() or not os.environ.get(key):
            raise ValueError(f'Missing credential environment variable: {key}')
        args += ['--env', key]  # Values never appear in argv or receipts.
    # Model/provider configuration lives in the reviewed image or explicit env.
    # No host HOME, SSH agent, Docker socket, repo, or other role is mounted.
    args += [settings['image'], *settings['argv']]
    return args


def run(config, episode, output):
    if os.name != 'posix':
        raise RuntimeError('Run on the Linux GPU host, inside tmux/screen')
    if not (os.environ.get('TMUX') or os.environ.get('STY')):
        raise RuntimeError('Start this long-running command inside tmux or screen')
    ep = json.loads((episode / 'episode.json').read_text(encoding='utf-8'))
    if ep['task_id'] != 'conv2d_v2':
        raise ValueError('Round 0 cannot run the held-out task')
    role = ep['role']
    bench.verify_inputs(episode, ep)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    state = output / 'state'
    state.mkdir()
    name = 'e2s-' + uuid.uuid4().hex
    args = command(config, role, episode.resolve(), state.resolve(), name)
    receipt = {'role': role, 'task_id': ep['task_id'], 'container': name,
               'harness': config[role]['harness'],
               'requested_model': config[role]['requested_model'],
               'served_model': None, 'status': 'failed',
               'episode_sha256': pack.digest(episode / 'episode.json'),
               'budget_seconds': config[role]['budget_seconds'],
               'note': 'Requested model is not proof of served model; audit native session logs.'}
    started = time.monotonic()
    launched = False
    try:
        if role == 'executor':
            check = subprocess.run(['gpustat', '--json'], capture_output=True, text=True,
                                   check=True, timeout=20)
            (output / 'gpu-before.json').write_text(check.stdout, encoding='utf-8')
            gpu = next(g for g in json.loads(check.stdout)['gpus']
                       if str(g['index']) == config.get('gpu_device', '0'))
            if gpu['memory.used'] >= gpu['memory.total'] or gpu.get('processes'):
                raise RuntimeError('Selected GPU is full or has active processes; choose an idle GPU')
        inspect = subprocess.run(['docker', 'image', 'inspect', config[role]['image'],
                                  '--format', '{{.Id}}'], capture_output=True, text=True,
                                 check=True, timeout=30)
        receipt['image_id'] = inspect.stdout.strip()
        # Pin the actual execution to the inspected content, even if tag moves.
        args[args.index(config[role]['image'])] = receipt['image_id']
        with (output / 'stdout.jsonl').open('wb') as stdout, (output / 'stderr.log').open('wb') as stderr:
            launched = True
            result = subprocess.run(args, input=b'Read TASK.md and complete the assigned role.\n',
                                    stdout=stdout, stderr=stderr,
                                    timeout=config[role]['budget_seconds'], check=False)
        receipt['exit_code'] = result.returncode
        bench.verify_inputs(episode, ep)
        required = (['generated/gpu-kernel-opt/SKILL.md', 'executor-task.md',
                     'inferred-task.md', 'evidence.json', 'generation.json']
                    if role == 'author' else ['submission.py'])
        receipt['outputs'] = {p: pack.digest(pack.confined_file(episode, p)) for p in required}
        if result.returncode == 0:
            receipt['status'] = 'harness_completed_pending_model_audit_and_evaluation'
    except subprocess.TimeoutExpired:
        receipt['status'] = 'timeout'
    except Exception as exc:
        receipt['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if launched:
            # Kill the whole dedicated container, including detached GPU children.
            cleanup = subprocess.run(['docker', 'rm', '-f', name], capture_output=True,
                                     text=True, timeout=30)
            receipt['container_cleanup_rc'] = cleanup.returncode
            if cleanup.returncode:
                receipt['status'] = 'cleanup_failed'
        receipt['wall_seconds'] = time.monotonic() - started
        write(output / 'receipt.json', receipt)
    return 0 if receipt['status'].startswith('harness_completed') else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    return run(json.loads(a.config.read_text(encoding='utf-8')), a.episode, a.output)


if __name__ == '__main__':
    raise SystemExit(main())

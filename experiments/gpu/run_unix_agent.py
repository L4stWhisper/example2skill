#!/usr/bin/env python3
"""AutoDL fallback: one fresh nonprivileged Unix UID per role invocation.

Coordinator runs as root. Never launch an answer-exposed agent as root.
Use only on the dedicated experiment server, with private role directories.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from baseline import bench, pack, write
from model_config import read_env
from native_config import configure

BASE = Path('/root/autodl-tmp/example2skill')


def run(config, episode, output, values=None, author_base_url=None):
    import pwd
    if os.geteuid() != 0 or not (os.environ.get('TMUX') or os.environ.get('STY')):
        raise RuntimeError('Coordinator must run as root inside tmux/screen')
    episode, output = episode.resolve(), output.absolute()
    if episode.parent != BASE / 'episodes' or output.parent != BASE / 'agent-runs':
        raise ValueError('Use dedicated data-disk episodes/ and agent-runs/ directories')
    for path in [episode, output, *output.parents]:
        if path.is_symlink():
            raise ValueError('Symlink deployment paths are forbidden')
    ep = json.loads((episode / 'episode.json').read_text(encoding='utf-8'))
    if ep['task_id'] != 'conv2d_v2':
        raise ValueError('Round 0 accepts only Conv2D')
    bench.verify_inputs(episode, ep)
    role = ep['role']
    cfg = config[role]
    expected = {'author': ('Z-code', 'GLM-5.3'),
                'executor': ('DeepSeek Harness', 'DeepSeek-V4.1-Flash')}[role]
    if (cfg['harness'], cfg['requested_model']) != expected:
        raise ValueError('Unexpected harness/model')
    if cfg.get('configuration_verified') is not True or not cfg.get('unix_argv'):
        raise ValueError('Configure and audit the native harness/model first')
    budget = cfg['budget_seconds']
    if type(budget) is not int or not 0 < budget <= 86400:
        raise ValueError('Invalid wall budget')
    # Fail before creating a UID if credentials are missing; never log values.
    credentials = {}
    for key in cfg.get('credential_env', []):
        source = values if values is not None else os.environ
        if not key.isidentifier() or not source.get(key):
            raise ValueError(f'Missing credential variable: {key}')
        credentials[key] = source[key]
    if output.exists():
        raise FileExistsError(output)
    if role == 'executor':
        check = subprocess.run(['/root/miniconda3/bin/python', '-m', 'gpustat', '--json'],
                               env={**os.environ, 'PYTHONPATH': str(BASE / 'runtime/python')},
                               capture_output=True, text=True, check=True, timeout=20)
        gpu = next(g for g in json.loads(check.stdout)['gpus']
                   if str(g['index']) == config.get('gpu_device', '0'))
        if gpu['memory.used'] >= gpu['memory.total'] or gpu.get('processes'):
            raise RuntimeError('Selected GPU is occupied')
    output.mkdir(parents=True, mode=0o700)
    state = output / 'state'
    state.mkdir(mode=0o700)
    if values is not None:
        credentials.update(configure(role, values, state, author_base_url))
    user = 'e2s_' + uuid.uuid4().hex[:16]
    subprocess.run(['useradd', '--system', '--no-create-home', '--home-dir', str(state),
                    '--shell', '/bin/bash', user], check=True)
    identity = pwd.getpwnam(user)
    uid, gid = identity.pw_uid, identity.pw_gid
    # Add traverse-only ACL to ancestors. No global chmod on /root.
    ancestors = set(episode.parents) | set(state.parents)
    for path in ancestors:
        if path == Path('/'):
            continue
        subprocess.run(['setfacl', '-m', f'u:{uid}:--x', str(path)], check=True)
    for root in (episode, state):
        paths = [root, *root.rglob('*')]
        if any(p.is_symlink() for p in paths):
            raise ValueError('Symlinks in role input are forbidden')
        for path in paths:
            os.chown(path, uid, gid)
        root.chmod(0o700)
    # Use setpriv, not a login shell; no user/root profile or ambient credentials.
    argv = ['setpriv', f'--reuid={uid}', f'--regid={gid}', '--clear-groups',
            '--no-new-privs', '--bounding-set=-all', '--inh-caps=-all',
            '--ambient-caps=-all', *cfg['unix_argv']]
    env = {'HOME': str(state), 'USER': user, 'LOGNAME': user,
           'PATH': config['runtime_path'], 'LANG': 'C.UTF-8',
           'PYTHONPATH': str(BASE / 'runtime/python'),
           'DSH_HOME': str(state / 'dsh'), 'DSH_AGENTS_HOME': str(state / 'agents'),
           'DSH_TELEMETRY_DISABLED': '1', 'DSH_PERMISSION_MODE': 'danger-full-access',
           'XDG_CACHE_HOME': str(state / 'cache'),
           'TORCH_EXTENSIONS_DIR': str(state / 'torch'),
           'TRITON_CACHE_DIR': str(state / 'triton'),
           'CUDA_VISIBLE_DEVICES': config.get('gpu_device', '0') if role == 'executor' else '',
           **credentials}
    receipt = {'role': role, 'user': user, 'uid': uid, 'gid': gid,
               'task_id': ep['task_id'], 'harness': cfg['harness'],
               'requested_model': cfg['requested_model'], 'served_model': None,
               'episode_sha256': pack.digest(episode / 'episode.json'),
               'budget_seconds': budget, 'status': 'failed',
               'isolation': 'fresh_unprivileged_uid_private_directories_no_shared_home'}
    start = time.monotonic()
    try:
        with (output / 'stdout.jsonl').open('wb') as out, (output / 'stderr.log').open('wb') as err:
            result = subprocess.run(argv, cwd=episode, env=env,
                                    input=b'Read TASK.md and complete the assigned role.\n',
                                    stdout=out, stderr=err, timeout=budget)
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
        # Dedicated UID: kills even descendants that escaped the process group.
        stopped = subprocess.run(['pkill', '-KILL', '-u', str(uid)], check=False)
        receipt['uid_cleanup_rc'] = stopped.returncode
        if stopped.returncode not in (0, 1):
            receipt['status'] = 'cleanup_failed'
        receipt['wall_seconds'] = time.monotonic() - start
        write(output / 'receipt.json', receipt)
    return 0 if receipt['status'].startswith('harness_completed') else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--env-file', type=Path, required=True)
    p.add_argument('--author-base-url', help='Optional private SSH-forward endpoint for the author')
    a = p.parse_args()
    raise SystemExit(run(json.loads(a.config.read_text(encoding='utf-8')), a.episode, a.output,
                         read_env(a.env_file), a.author_base_url))

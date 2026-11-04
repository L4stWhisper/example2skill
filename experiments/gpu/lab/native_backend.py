"""AutoDL backend: fresh Unix identity per role, private workspaces, no root agents."""
import json
import os
from pathlib import Path
import pwd
import subprocess
import time
import uuid

from model_config import read_env
from native_config import configure, shared_runtime_path


def prepare_identity(C, base, role, workspace, state):
    """Serialize shared ACL edits and allocate non-overlapping worker identities."""
    import fcntl
    with (base / 'private/identity-setup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        name = 'e2s_' + uuid.uuid4().hex[:16]
        command = ['useradd', '--no-create-home', '--home-dir', str(state), '--shell', '/bin/bash']
        if C.get('uid_base') is not None:
            uid = int(C['uid_base'])
            while True:
                try:
                    pwd.getpwuid(uid)
                    uid += 1
                except KeyError:
                    break
            if uid >= int(C['uid_base']) + 1000:
                raise RuntimeError('Worker identity range exhausted')
            command += ['--uid', str(uid)]
        else:
            command += ['--system']
        subprocess.run([*command, name], check=True)
        identity = pwd.getpwnam(name)
        uid, gid = identity.pw_uid, identity.pw_gid
        for ancestor in set(workspace.parents) | set(state.parents):
            if ancestor != Path('/'):
                subprocess.run(['setfacl', '-m', f'u:{uid}:--x', str(ancestor)], check=True)
        for root in (workspace, state):
            paths = [root, *root.rglob('*')]
            if any(p.is_symlink() for p in paths):
                raise ValueError('Symlink role files are forbidden')
            for p in paths:
                os.chown(p, uid, gid)
            root.chmod(0o700)
        if role == 'executor' and (workspace / 'episode.json').exists():
            os.chown(workspace, 0, gid)
            workspace.chmod(0o1770)
            for rel in ('ref', 'scorer', 'tools', 'task-skill', 'TASK.md',
                        'platform-contract.md', 'task-input.md', 'episode.json'):
                item = workspace / rel
                if not item.exists():
                    raise RuntimeError('Missing frozen executor input: ' + rel)
                for p in [item, *item.rglob('*')] if item.is_dir() else [item]:
                    os.chown(p, 0, gid)
                    p.chmod(0o550 if p.is_dir() else 0o440)
        return name, uid, gid


def run(C, base, role, workspace, run, argv, prompt, gpu, seconds, save, gpu_gate):
    if role == 'executor' and C.get('require_full_window') and not C.get('auc_clock_file'):
        raise ValueError('Full-window execution requires the shared AUC clock file')
    if os.geteuid() != 0:
        raise RuntimeError('Native coordinator requires root; agents always drop privilege')
    receipt_path = run / 'receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['status'] != 'completed':
            raise RuntimeError('Prior failed run requires inspection')
        return receipt
    if run.exists():
        raise RuntimeError('Unfinished run requires inspection')
    run.mkdir(parents=True, mode=0o700)
    state = run / 'state'
    state.mkdir(mode=0o700)
    (state / 'tmp').mkdir(mode=0o700)
    runtime = Path(C['runtime'])
    native = {}
    if role in ('author', 'review', 'executor'):
        values = read_env(base / 'private/models.env')
        if C.get('school_relay'):
            from model_relay import effective_values
            values = effective_values(values)
        native = configure('author' if role == 'review' else role, values, state,
                           author_base_url=C['author_base_url'],
                           executor_limits=C.get('executor_command_limits') if role == 'executor' else None,
                           executor_budget_only=role == 'executor' and C.get('executor_command_policy') == 'budget_only',
                           executor_budget_seconds=C.get('executor_window_seconds',3600))
        if role != 'executor':
            native['ZCODE_BUILTIN_PROVIDER_CONFIG_FILE'] = str(runtime / 'zcode-3.14.4/squashfs-root/resources/config/provider/zcode-builtin.json')
    if gpu:
        gpu_gate(run)
    name, uid, gid = prepare_identity(C, base, role, workspace, state)
    env = {'HOME': str(state), 'USER': name, 'LOGNAME': name, 'LANG': 'C.UTF-8',
           'PATH': shared_runtime_path(runtime, C['runtime_path']), 'PYTHONPATH': str(runtime / 'python'),
           'TMPDIR': str(state / 'tmp'), 'XDG_CACHE_HOME': str(state / 'cache'),
           'TORCH_EXTENSIONS_DIR': str(state / 'torch'), 'TRITON_CACHE_DIR': str(state / 'triton'),
           'DSH_HOME': str(state / 'dsh'), 'DSH_AGENTS_HOME': str(state / 'agents'),
           'DSH_TELEMETRY_DISABLED': '1', 'DSH_PERMISSION_MODE': 'danger-full-access',
           'CUDA_VISIBLE_DEVICES': C['gpu_uuid'] if gpu else '', **native}
    argv = [a.replace('/opt/zcode/', str(runtime / 'zcode-3.14.4') + '/') for a in argv]
    identity_argv = ['setpriv', f'--reuid={uid}', f'--regid={gid}', '--clear-groups',
                     '--no-new-privs', '--bounding-set=-all', '--inh-caps=-all', '--ambient-caps=-all']
    argv = [*identity_argv, *argv]
    receipt = {'role': role, 'status': 'failed', 'user': name, 'uid': uid,
               'seconds_limit': seconds, 'started_at': time.time(),
               'isolation': 'fresh_unprivileged_uid_private_directories',
               'gpu_uuid': C['gpu_uuid'] if gpu else None}
    # Actual permission probes, before any answer-blind agent starts.
    if role == 'executor':
        if 'executor_forbidden_files' in C:
            # An executor-only server has no exemplar or control answers at all.
            names = C['executor_forbidden_files']
            if not isinstance(names, list) or 'private/models.env' not in names:
                raise ValueError('Executor isolation must probe private model credentials')
            paths = []
            for rel in names:
                path = Path(rel)
                if path.is_absolute() or '..' in path.parts or not path.parts:
                    raise ValueError('Unsafe executor isolation probe')
                paths.append(base / path)
        else:
            paths = [base / 'bundle/author-input/artifact/submission.py', base / 'private/models.env']
            if (workspace / 'episode.json').exists():
                paths.append(base / 'controls/suboptimal/submission.py')
        receipt['answer_isolation'] = {}
        for p in paths:
            if not p.is_file():
                raise RuntimeError('Expected isolation probe source missing')
            probe = subprocess.run(['setpriv', f'--reuid={uid}', f'--regid={gid}',
                                    '--clear-groups', '--no-new-privs', '--bounding-set=-all',
                                    'test', '-r', str(p)], check=False)
            receipt['answer_isolation'][str(p)] = probe.returncode == 1
        if not all(receipt['answer_isolation'].values()):
            raise RuntimeError('Executor can read an answer/private file')
    save(run / 'launch.json', receipt)
    start = time.monotonic()
    try:
        if gpu and role in ('executor', 'evaluator'):
            # Check under the exact dropped identity, before accepting any score.
            probe = '''import json,shutil,subprocess,sys
import torch,os,sysconfig
from pathlib import Path
assigned=os.environ['CUDA_VISIBLE_DEVICES']
observed='GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
assert observed==assigned, 'GPU affinity mismatch: '+str((assigned,observed))
assert (Path(sysconfig.get_path('include'))/'Python.h').is_file(), 'Missing Python development headers'
tools={name:shutil.which(name) for name in ('ninja','nvcc','c++')}
assert all(tools.values()), 'Missing shared build tools: '+str(tools)
versions={name:subprocess.check_output([name,'--version'],text=True).strip()[:1000] for name in tools}
print(json.dumps({'tools':tools,'versions':versions,'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'assigned_gpu_uuid':assigned,'observed_gpu_uuid':observed}))
'''
            preflight = subprocess.run([*identity_argv, C['python'], '-c', probe],
                                       cwd=workspace, env=env, capture_output=True, text=True, timeout=60)
            save(run / 'runtime-preflight.json', {
                'rc': preflight.returncode, 'stdout': preflight.stdout,
                'stderr': preflight.stderr[-2000:]})
            if preflight.returncode:
                receipt['status'] = 'runtime_preflight_failed'
                raise RuntimeError('Shared build-tool preflight failed: ' + str(run / 'runtime-preflight.json'))
        with (run / 'stdout.jsonl').open('wb') as out, (run / 'stderr.log').open('wb') as err:
            if role == 'executor' and C.get('auc_clock_file'):
                # Root-only origin shared with the scorer service. Preflight is
                # outside the one-hour Agent budget; all Agent work is inside it.
                clock_start = time.monotonic()
                save(Path(C['auc_clock_file']), {'monotonic_start': clock_start,
                                               'wall_start': time.time(), 'budget_s': seconds})
                receipt['active_budget_started_at'] = time.time()
                save(run / 'launch.json', receipt)
            timeout = seconds
            if C.get('deadline_monotonic') is not None:
                timeout = min(timeout, C['deadline_monotonic'] - time.monotonic())
                if timeout <= 0:
                    raise subprocess.TimeoutExpired(argv, seconds)
            if role == 'executor' and C.get('require_full_window'):
                from full_window import run_window
                def clean_turn():
                    result = subprocess.run(['pkill', '-KILL', '-u', str(uid)], check=False)
                    if result.returncode not in (0, 1):
                        raise RuntimeError('Failed to clean executor children between continuations')
                window = run_window(argv, workspace, env, prompt, out, err,
                                    min(clock_start + seconds, C.get('deadline_monotonic', clock_start + seconds)),
                                    lambda turns: save(run / 'continuations.json', turns), clean_turn)
                receipt.update(status=window['status'], session_id=window['session_id'],
                               continuation_count=max(0, len(window['turns'])-1),
                               active_wall_seconds=time.monotonic()-clock_start)
            else:
                p = subprocess.run(argv, cwd=workspace, env=env, input=prompt.encode(),
                                   stdout=out, stderr=err, timeout=timeout)
                receipt['exit_code'] = p.returncode
                receipt['status'] = 'completed' if p.returncode == 0 else 'failed'
    except subprocess.TimeoutExpired:
        receipt['status'] = 'timeout'
    finally:
        clean = subprocess.run(['pkill', '-KILL', '-u', str(uid)], check=False)
        receipt['cleanup_rc'] = 0 if clean.returncode in (0, 1) else clean.returncode
        if receipt['cleanup_rc']:
            receipt['status'] = 'cleanup_failed'
        receipt['wall_seconds'] = time.monotonic() - start
        save(receipt_path, receipt)
    if receipt['status'] != 'completed':
        raise RuntimeError(f'{role} did not finish: {receipt_path}')
    return receipt

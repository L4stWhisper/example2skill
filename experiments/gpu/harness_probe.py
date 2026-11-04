"""Native tool-use smoke test, in an empty workspace with a dedicated UID."""
import argparse
import json
import os
from pathlib import Path
import pwd
import subprocess
import time
import uuid

from model_config import read_env
from native_config import configure, BASE


def run(role, values, config, author_base_url=None):
    root = BASE / 'harness-probes' / (role + '-' + uuid.uuid4().hex[:10])
    workspace, home = root / 'workspace', root / 'home'
    workspace.mkdir(parents=True, mode=0o700)
    home.mkdir(mode=0o700)
    native = configure(role, values, home, author_base_url)
    user = 'e2s_' + uuid.uuid4().hex[:16]
    subprocess.run(['useradd', '--system', '--no-create-home', '--home-dir', str(home),
                    '--shell', '/bin/bash', user], check=True)
    ident = pwd.getpwnam(user)
    for parent in home.parents:
        if parent != Path('/'):
            subprocess.run(['setfacl', '-m', f'u:{ident.pw_uid}:--x', str(parent)], check=True)
    for parent in (home, workspace):
        for path in [parent, *parent.rglob('*')]:
            os.chown(path, ident.pw_uid, ident.pw_gid)
    prompt = 'Use a filesystem or shell tool to write SMOKE_OK.txt containing exactly OK. Then finish. Do not read outside the working directory or delegate.'
    argv = ['setpriv', f'--reuid={ident.pw_uid}', f'--regid={ident.pw_gid}',
            '--clear-groups', '--no-new-privs', '--bounding-set=-all',
            '--inh-caps=-all', '--ambient-caps=-all']
    native_argv = list(config[role]['unix_argv'])
    if role == 'author':
        native_argv[native_argv.index('--prompt') + 1] = prompt
    argv += native_argv
    env = {'HOME': str(home), 'USER': user, 'LOGNAME': user, 'LANG': 'C.UTF-8',
           'PATH': config['runtime_path'], 'PYTHONPATH': str(BASE / 'runtime/python'),
           'DSH_HOME': str(home / 'dsh'), 'DSH_AGENTS_HOME': str(home / 'agents'),
           'DSH_TELEMETRY_DISABLED': '1', 'DSH_PERMISSION_MODE': 'danger-full-access',
           'CUDA_VISIBLE_DEVICES': '', **native}
    receipt = {'role': role, 'scope': 'empty_workspace_tool_probe_no_training_artifact',
               'user': user, 'status': 'failed'}
    started = time.monotonic()
    try:
        with (root / 'stdout.jsonl').open('wb') as out, (root / 'stderr.log').open('wb') as err:
            result = subprocess.run(argv, cwd=workspace, env=env, input=prompt.encode(),
                                    stdout=out, stderr=err, timeout=300)
        receipt['rc'] = result.returncode
        marker = workspace / 'SMOKE_OK.txt'
        receipt['marker_correct'] = marker.is_file() and marker.read_text().strip() == 'OK'
        if result.returncode == 0 and receipt['marker_correct']:
            receipt['status'] = 'passed'
    except subprocess.TimeoutExpired:
        receipt['status'] = 'timeout'
    finally:
        subprocess.run(['pkill', '-KILL', '-u', str(ident.pw_uid)], check=False)
    receipt['seconds'] = time.monotonic() - started
    (root / 'receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({'path': str(root), **receipt}))
    return receipt['status'] == 'passed'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--role', required=True, choices=['author', 'executor'])
    p.add_argument('--env-file', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--author-base-url')
    a = p.parse_args()
    ok = run(a.role, read_env(a.env_file), json.loads(Path(a.config).read_text()), a.author_base_url)
    raise SystemExit(0 if ok else 1)
